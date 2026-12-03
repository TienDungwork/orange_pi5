#include "plates.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace aibox {

static const char* LOGN = "aibox.rules";

// ------------------------------------------------------------------ plate text helpers
std::string normalize_plate(const std::optional<std::string>& text) {
    // str(text or "").upper().replace("Đ", "D") then drop anything not [0-9A-Z]; non-ASCII letters whose upper() is
    // ASCII are mapped too (đ/Đ -> D, dotless ı -> I, long ſ -> S)
    std::string out;
    if (!text) return out;
    const std::string& s = *text;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            char u = static_cast<char>(std::toupper(c));
            if ((u >= '0' && u <= '9') || (u >= 'A' && u <= 'Z')) out.push_back(u);
            ++i;
            continue;
        }
        size_t n = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
        if (i + n > s.size()) break;  // truncated UTF-8 sequence
        if (n == 2) {
            unsigned cp = ((c & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
            if (cp == 0x110 || cp == 0x111) out.push_back('D');
            else if (cp == 0x131) out.push_back('I');
            else if (cp == 0x17F) out.push_back('S');
        }
        i += n;
    }
    return out;
}

static bool all_digit(const std::string& s, size_t from, size_t to) {
    for (size_t i = from; i < to; ++i)
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    return true;
}

// (\d{2}[A-Z]{1,2}\d?)(\d{tail}) fullmatch -> length of group 1 (0 = no match)
static size_t plate_head(const std::string& p, size_t tail) {
    if (p.size() < 2 + 1 + tail || !all_digit(p, 0, 2)) return 0;
    for (size_t letters = 1; letters <= 2; ++letters) {
        bool ok = true;
        for (size_t i = 2; i < 2 + letters; ++i)
            if (i >= p.size() || p[i] < 'A' || p[i] > 'Z') ok = false;
        if (!ok) break;
        for (size_t dig = 0; dig <= 1; ++dig) {
            size_t head = 2 + letters + dig;
            if (head + tail != p.size()) continue;
            if (all_digit(p, 2 + letters, p.size())) return head;  // the optional digit + the tail are digits
        }
    }
    return 0;
}

std::string format_plate(const std::string& plate) {
    if (size_t h = plate_head(plate, 5)) return plate.substr(0, h) + "-" + plate.substr(h, 3) + "." + plate.substr(h + 3);
    if (size_t h = plate_head(plate, 4)) return plate.substr(0, h) + "-" + plate.substr(h);
    return plate;
}

bool plate_is_good(const std::string& text) {
    static const char* styles[] = {"NNCNNNNN", "NNCNNNNNN", "CCNNNN", "NNCNNNN", "NNCCNNNN", "NNCCNNNNN"};
    for (const char* st : styles) {
        std::string s(st);
        if (s.size() != text.size()) continue;
        bool ok = true;
        for (size_t i = 0; i < s.size() && ok; ++i) {
            unsigned char ch = static_cast<unsigned char>(text[i]);
            ok = s[i] == 'N' ? std::isdigit(ch) != 0 : std::isalpha(ch) != 0;
        }
        if (ok) return true;
    }
    return false;
}

double iou(const Obj& a, const Obj& b) {
    double ix = std::max(0.0, std::min(a.x + a.w, b.x + b.w) - std::max(a.x, b.x));
    double iy = std::max(0.0, std::min(a.y + a.h, b.y + b.h) - std::max(a.y, b.y));
    double inter = ix * iy;
    double u = a.w * a.h + b.w * b.h - inter;
    return u > 0 ? inter / u : 0.0;
}

static double num_or0(const json& d, const char* k) {  // (d.get(k) or 0)
    json v = get_or_null(d, k);
    return py_truthy(v) ? py_float(v).value_or(0.0) : 0.0;
}

// ------------------------------------------------------------------ PlateRead
double PlateRead::score() const { return conf * std::log1p(std::max(1.0, area)); }

std::optional<PlateRead> PlateRead::from(const Attr& a) {
    PlateRead r;
    r.text = normalize_plate(a.text);
    if (r.text.size() < 5 || r.text.size() > 10) return std::nullopt;
    r.conf = a.conf.value_or(1.0);
    r.area = num_or0(a.raw, "area");
    // a NaN conf / an "area": inf would win every comparison (Python: an inf weight won every vote)
    if (!std::isfinite(r.conf) || !std::isfinite(r.area)) return std::nullopt;
    r.good = plate_is_good(r.text);
    return r;
}

bool better(const PlateRead& a, const PlateRead& b) {
    if (a.good != b.good) return a.good;
    return a.score() > b.score();
}

// ------------------------------------------------------------------ PlateRecognition
PlateRecognition::PlateRecognition(const json& rule, std::shared_ptr<RuleContext> c)
    : PlateRecognition(rule, std::move(c), *rule_type("plate_recognition")) {}

PlateRecognition::PlateRecognition(const json& rule, std::shared_ptr<RuleContext> c, const RuleTypeInfo& inf)
    : Rule(rule, std::move(c), inf) {
    json a = get_or_null(cfg, "alert_on");
    alert_on = py_truthy(a) ? py_str(a) : "all";
    min_text_conf = cfg_float("min_text_conf", 0.2);
    early_conf = cfg_float("early_conf", default_early_conf);
    certain_conf = cfg_float("certain_conf", default_certain_conf);
    auto early_cfg = [&](const std::string& suffix, const DecideEarly& def) {
        return DecideEarly{std::max(0.0, cfg_float(("early_area" + suffix).c_str(), def.early_area)),
                           std::max(0.0, cfg_float(("decide_after_s" + suffix).c_str(), def.decide_after_s))};
    };
    car_early = early_cfg("", default_car_early);
    motorbike_early = early_cfg("_motorbike", default_motorbike_early);
    dedupe_s = std::max(cooldown_s, min_dedupe_s);
    PlateRecognition::set_context(ctx);
}

void PlateRecognition::set_context(std::shared_ptr<RuleContext> c) {
    Rule::set_context(std::move(c));
    lists.clear();
    for (const json& p : ctx->plates) {
        json pl = get_or_null(p, "plate");
        std::string n = normalize_plate(py_truthy(pl) ? std::optional<std::string>(py_str(pl)) : std::nullopt);
        if (!n.empty()) lists[n] = p;
    }
}

void PlateRecognition::drop_vehicles(const std::set<TrackKey>* live) {
    auto drop = [&](auto& d) {
        if (!live)
            d.clear();
        else
            d.erase_if([&](const TrackKey& r, const auto&) { return !live->count(r); });
    };
    drop(best_read);
    drop(tally);
    drop(reads);
    drop(decided);
    drop(was_in_zone);
    drop(zone_since);
    drop(out_frames);
    drop(fired);
    drop(shot_ts);
    drop(shot_n);
    drop(shot_plate);
}

void PlateRecognition::reset() {
    Rule::reset();
    drop_vehicles(nullptr);
    members.clear();
    fire_next.clear();
    for (const auto& [k, req] : shots) shot_discard.push_back(req);
    shots.clear();
}

void PlateRecognition::set_shot(const TrackKey& key, const std::string& req, long long ts, const json& box,
                                const std::optional<TrackKey>& track) {
    const std::string* old = shots.get(key);
    if (old && !old->empty()) shot_discard.push_back(*old);
    shots.set(key, req);
    if (py_truthy(box))
        shot_plate.set(key, ShotPlate{ts, box, track ? *track : key});
    else
        shot_plate.erase(key);
}

// The vehicle tracks whose plate the engine still has to read (engine crop_only): tracks of this rule's classes whose
// vehicle (root track, so every linked track too) is not decided yet, and - with a zone - whose box centre is inside
// it. Detection / tracking stay whole-frame. Python returns None ("every track") without a zone, so decided vehicles
// were cropped (plate_det + plate_ocr) for as long as they stayed in the picture; here a decided vehicle is never
// cropped again, with or without a zone (C3, 2026-10-23 plate flow).
std::optional<std::set<TrackKey>> PlateRecognition::plate_tracks(const std::vector<Obj>& objs) {
    std::set<TrackKey> out;
    for (const Obj& o : objs)
        // seen: a track of this rule (confirmed score); a box under the confidence never makes an event, so it is not
        // read either
        if (classes.count(o.cls) && seen.contains(o.key()) && !decided.contains(root(o.key())) && (!polygon || in_zone(o)))
            out.insert(o.key());
    return out;
}

TrackKey PlateRecognition::root(TrackKey key) const {
    for (size_t guard = 0; guard <= alias.size(); ++guard) {  // the alias graph has no cycles; bounded anyway
        const TrackKey* next = alias.get(key);
        if (!next) return key;
        key = *next;
    }
    LOGE(LOGN, "rule %s: alias cycle at %s %d", py_str(id).c_str(), key.cls.c_str(), key.track);
    return key;
}

std::set<TrackKey> PlateRecognition::members_of(const TrackKey& r) const {
    const auto* m = members.get(r);
    if (m && !m->empty()) return *m;
    return {r};
}

void PlateRecognition::link(TrackKey a, TrackKey b) {
    a = root(a);
    b = root(b);
    if (a == b || (decided.contains(a) && decided.contains(b))) return;  // two decided vehicles stay apart
    if (decided.contains(a) && !decided.contains(b)) std::swap(a, b);    // a decided vehicle stays the root
    alias.set(a, b);
    std::set<TrackKey> merged = members_of(b);
    auto ma = members.pop(a);
    if (ma)
        merged.insert(ma->begin(), ma->end());
    else
        merged.insert(a);
    members.set(b, merged);
    if (auto ta = tally.pop(a)) {  // the votes of both tracks add up
        auto& tb = tally[b];
        for (const auto& [text, t] : *ta) {
            Tally& x = tb[text];
            if (x.n == 0 || better(t.best, x.best)) x.best = t.best;
            x.score += t.score;
            x.n += t.n;
        }
    }
    if (auto ra = best_read.pop(a)) {
        const PlateRead* rb = best_read.get(b);
        if (!rb || better(*ra, *rb)) best_read.set(b, *ra);
    }
    if (!decided.contains(b) && tally.contains(b) && !tally.at(b).empty()) best_read.set(b, vote_winner(b));
    int ra = reads.pop(a).value_or(0);
    reads.set(b, reads.get_or(b, 0) + ra);
    if (was_in_zone.pop(a).value_or(false)) was_in_zone.set(b, true);
    if (auto t = zone_since.pop(a); t && *t < zone_since.get_or(b, *t + 1)) zone_since.set(b, *t);  // the earlier
    if (fired.pop(a).value_or(false)) fired.set(b, true);  // a reported track joins b: the vehicle is reported
    out_frames.erase(a);
    decided.erase(a);
    if (auto v = shot_ts.pop(a); v && !shot_ts.contains(b)) shot_ts.set(b, *v);
    if (auto v = shot_n.pop(a); v && !shot_n.contains(b)) shot_n.set(b, *v);
    if (auto v = shot_plate.pop(a); v && !shot_plate.contains(b)) shot_plate.set(b, *v);
    if (shots.contains(a)) {
        auto sa = shots.pop(a);
        if (shots.contains(b))
            shot_discard.push_back(*sa);
        else
            shots.set(b, *sa);
    }
    auto ta = track_last_.find(a);
    if (ta != track_last_.end()) {
        double va2 = ta->second;
        track_last_.erase(ta);
        auto tb = track_last_.find(b);
        track_last_[b] = std::max(va2, tb == track_last_.end() ? -1e18 : tb->second);
    }
    label_vehicle(b);
}

// The LiveView label of every track of the vehicle: the decided plate, or - before the decision - the best read so far
// with " ?" (Python labelled decided vehicles only; most decisions come when the vehicle leaves the zone or is lost,
// so the box showed "car 1139" for its whole pass). No valid read yet: no label (the LiveView shows the class name).
void PlateRecognition::label_vehicle(const TrackKey& r) {
    std::string lab;
    if (const json* d = decided.get(r)) {
        // a decided text that is not a Vietnamese layout ("1C980") stays marked unsure: integrations (Nx) only take
        // a label without " ?" as the vehicle's plate
        lab = py_str(get_or_null(*d, "plate_display"));
        if (!py_truthy(get_or_null(*d, "valid"))) lab += " ?";
    } else if (const PlateRead* b = best_read.get(r); b && b->good)  // OCR noise ("9C355") is not shown
        lab = format_plate(b->text) + " ?";
    if (lab.empty()) return;
    for (const auto& m : members_of(r)) labels[m] = lab;
}

void PlateRecognition::link_tracks(double now, const std::vector<Obj>& objs) {
    std::vector<Obj> live;
    std::set<TrackKey> keys;
    for (const Obj& o : objs) {
        keys.insert(o.key());
        if (!o.held) live.push_back(o);
    }
    for (const Obj& o : live) {  // a new track where an undecided one was lost moments ago
        if (first.contains(o.key())) continue;
        first.set(o.key(), now);
        bool moto = o.cls == "motorbike";
        std::optional<TrackKey> best;
        double best_d = 1e9;
        for (const auto& [k, t] : seen) {
            if (keys.count(k) || now - t > link_s || (k.cls == "motorbike") != moto || decided.contains(root(k))) continue;
            auto pi = boxes.find(k);
            if (pi == boxes.end()) continue;
            const Obj& p = pi->second;
            double ratio = (o.w * o.h) / std::max(1e-9, p.w * p.h);
            if (!(0.5 <= ratio && ratio <= 2.0)) continue;
            Point a = o.anchor(), b = p.anchor();
            double d = std::hypot(a.x - b.x, a.y - b.y);
            if (d <= 0.35 * std::max(p.w, p.h) && d < best_d) {
                best = k;
                best_d = d;
            }
        }
        if (best) link(o.key(), *best);
    }
    for (size_t i = 0; i < live.size(); ++i)  // one vehicle, two class tracks; same class = two vehicles
        for (size_t j = i + 1; j < live.size(); ++j) {
            const Obj& a = live[i];
            const Obj& b = live[j];
            if (a.cls != b.cls && root(a.key()) != root(b.key()) && iou(a, b) >= link_iou) {
                bool a_older = first.get_or(a.key(), now) <= first.get_or(b.key(), now);
                const Obj& older = a_older ? a : b;
                const Obj& newer = a_older ? b : a;
                link(newer.key(), older.key());
            }
        }
}

std::optional<Obj> PlateRecognition::latest_box(const TrackKey& r) const {
    std::optional<TrackKey> best;
    double best_t = 0;
    for (const auto& m : members_of(r)) {
        if (!boxes.count(m)) continue;
        double t = seen.get_or(m, -1e18);
        if (!best || t > best_t) {
            best = m;
            best_t = t;
        }
    }
    if (!best) return std::nullopt;
    return boxes.at(*best);
}

std::optional<TrackKey> PlateRecognition::key_for(const Attr& a) const {
    if (a.cls && !a.cls->empty()) return TrackKey{*a.cls, a.track};
    // attr without cls: the most recently seen vehicle track with this id
    std::optional<TrackKey> best;
    double best_t = 0;
    for (const auto& [k, t] : seen) {
        if (k.track != a.track) continue;
        if (!best || t > best_t) {
            best = k;
            best_t = t;
        }
    }
    return best;
}

double PlateRecognition::last_seen_of(const TrackKey& r) const {
    double last = -1e18;
    for (const auto& m : members_of(r)) last = std::max(last, seen.get_or(m, -1e18));
    return last;
}

std::vector<TrackKey> PlateRecognition::keys_by_recency(const TrackKey& r) const {
    auto ms = members_of(r);
    std::vector<TrackKey> out(ms.begin(), ms.end());
    std::stable_sort(out.begin(), out.end(),
                     [&](const TrackKey& x, const TrackKey& y) { return -seen.get_or(x, 0.0) < -seen.get_or(y, 0.0); });
    return out;
}

std::vector<Event> PlateRecognition::on_attr(const Attr& a, long long ts_ms, double now) {
    // vehicle_attr (brand / colour / seats): kept per vehicle by CameraRules (vehicle_attrs.hpp), merged into the events
    if (a.kind != "plate") return {};
    auto read = PlateRead::from(a);
    if (!read || read->conf < min_text_conf) return {};
    auto k = key_for(a);
    if (!k || !classes.count(k->cls)) return {};
    TrackKey key = root(*k);
    // a decided vehicle is not read any more (crop_only); a read still in flight when it was decided (~100 ms) is
    // ignored: no shot request either (its event, if any, comes from on_frame)
    if (decided.contains(key)) return {};
    reads.set(key, reads.get_or(key, 0) + 1);
    // an early-grade read is the vehicle's plate even if the vote favoured another text (those reads were not good
    // enough to decide on: too small or too unsure)
    bool early = decides_early(*read, k->cls);
    Tally& t = tally[key][read->text];
    const bool rep = t.n == 0 || better(*read, t.best);  // this read is now the best read of its text
    if (rep) t.best = *read;
    t.score += read->score();
    t.n += 1;
    const PlateRead win = early ? *read : vote_winner(key);
    const PlateRead* cur = best_read.get(key);
    bool shot = false;
    const bool changed = !cur || cur->text != win.text || better(win, *cur);
    if (early || changed) {
        best_read.set(key, win);
        // the event image follows the read behind the plate (its plate box is the crop)
        if (early || (rep && win.text == read->text)) shot = want_shot(key, ts_ms);
    }
    if (early)
        decide(key);
    else
        label_vehicle(key);
    // the shot of this read is only requested once on_attr returns (Core::sync_shots): an event that is to carry it
    // goes out with the next frame instead
    if (shot) {
        if (early) fire_next.push_back(key);
        return {};
    }
    return maybe_fire(key, ts_ms, now);
}

// The event image follows the best read (the plate crop must show the text that was decided); bounded: max_shots per
// vehicle, at least shot_gap_ms apart
bool PlateRecognition::want_shot(const TrackKey& key, long long ts_ms) {
    if (!takes_shots || shot_n.get_or(key, 0) >= max_shots) return false;
    if (const long long* last = shot_ts.get(key); last && ts_ms - *last < shot_gap_ms) return false;
    shot_ts.set(key, ts_ms);
    shot_n.set(key, shot_n.get_or(key, 0) + 1);
    shot_wanted.push_back(key);
    return true;
}

PlateRead PlateRecognition::vote_winner(const TrackKey& key) const {
    const auto& tl = tally.at(key);
    const Tally* best = nullptr;
    for (const auto& [text, t] : tl) {
        if (!best) {
            best = &t;
            continue;
        }
        if (t.best.good != best->best.good) {  // a Vietnamese layout over any other text
            if (t.best.good) best = &t;
            continue;
        }
        if (t.score > best->score || (t.score == best->score && better(t.best, best->best))) best = &t;
    }
    return best->best;
}

bool PlateRecognition::decides_early(const PlateRead& r, const std::string& cls) const {
    return r.good && r.conf >= early_conf && r.area >= early_for(cls).early_area;
}

bool PlateRecognition::pending(const TrackKey& key) const { return best_read.contains(key) && !decided.contains(key); }

void PlateRecognition::decide(const TrackKey& key) {
    const PlateRead& best = best_read.at(key);
    const std::string& plate = best.text;
    auto li = lists.find(plate);
    json entry = li == lists.end() || !py_truthy(li->second) ? json::object() : li->second;
    json lv = get_or_null(entry, "list");
    json lst = (lv.is_string() && (lv == "white" || lv == "black")) ? lv : json();
    json d = {{"plate", plate},
              {"plate_display", format_plate(plate)},
              {"list", lst},
              {"owner", get_or_null(entry, "owner")},
              {"reads", reads.get_or(key, 0)},
              {"votes", tally.contains(key) && tally.at(key).count(plate) ? tally.at(key).at(plate).n : 1},
              {"read_conf", py_round(best.conf, 3)},
              {"valid", best.good},
              // not certain: probably one character off (an unsure read / not a Vietnamese layout)
              {"certain", best.good && best.conf >= certain_conf}};
    decided.set(key, d);
    label_vehicle(key);
}

bool PlateRecognition::alerting(const json& d) const {
    json l = get_or_null(d, "list");
    if (alert_on == "blacklist") return l == "black";
    if (alert_on == "unknown") return l != "white";
    return true;
}

void PlateRecognition::touch_plate(const std::string& plate, double now) {
    plate_last.erase(plate);  // moved to the end: the oldest entries go first when the bound is hit
    plate_last.set(plate, now);
}

std::vector<Event> PlateRecognition::maybe_fire(const TrackKey& key_in, long long ts_ms, double now, bool gone) {
    TrackKey key = root(key_in);
    const json* dp = decided.get(key);
    auto o = latest_box(key);
    if (!dp || !o) return {};
    json d = *dp;
    bool alert = alerting(d);
    bool black = get_or_null(d, "list") == "black";
    if (alert && black)
        for (const auto& m : members_of(key)) violating.insert(m);
    bool inz = was_in_zone.get_or(key, false) || (!gone && in_zone(*o));
    // one event per vehicle: `fired` lives with the vehicle (Python: the track cooldown entry, which expires after
    // track_cooldown_s - a car parked in view for 5 min fired again)
    if (!alert || (o->held && !gone) || !inz || fired.contains(key)) return {};
    std::string plate = py_str(d["plate"]);
    auto last = plate_last.get(plate) ? std::optional<double>(*plate_last.get(plate)) : std::nullopt;
    touch_plate(plate, now);
    fired.set(key, true);
    if (last && now - *last < dedupe_s) {
        track_last_[key] = now;  // this plate was just reported (another track of the same vehicle)
        return {};
    }
    bool certain = py_truthy(d["certain"]);
    std::string disp = py_str(d["plate_display"]);
    std::string t, sev;
    if (black) {
        t = "Xe trong danh sách đen: " + disp;
        sev = "critical";
    } else if (get_or_null(d, "list") == "white") {
        t = "Xe trong danh sách trắng: " + disp;
        sev = "info";
    } else if (!certain) {
        t = "Biển số (chưa chắc chắn): " + disp;
        sev = "info";
    } else {
        t = "Biển số: " + disp;
        sev = "info";
    }
    Event ev = make_event(ts_ms, &*o, d, t, disp);
    ev.image_max_w = image_max_w;
    track_last_[key] = now;
    json cs = get_or_null(cfg, "severity");
    ev.severity = py_truthy(cs) ? py_str(cs) : sev;
    ev.keys = keys_by_recency(key);
    auto shot = shots.pop(key);
    if (shot) ev.shot = *shot;
    if (auto sp = shot_plate.pop(key)) {
        ev.plate_ts = sp->ts;
        ev.plate_box = BBox::from_json(sp->box);
        std::vector<TrackKey> ks{sp->track};
        for (const auto& m : ev.keys)
            if (m != sp->track) ks.push_back(m);
        ev.keys = ks;  // the read's own track first
    }
    return {ev};
}

std::vector<Event> PlateRecognition::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    link_tracks(now, objs);
    std::vector<Event> events;
    // fired as if gone: the deciding read was a real detection, the tracker may only hold (predict) the vehicle now
    for (const TrackKey& k : std::exchange(fire_next, {})) {
        auto e = maybe_fire(k, ts_ms, now, true);
        events.insert(events.end(), e.begin(), e.end());
    }
    for (const Obj& o : objs) {
        TrackKey r = root(o.key());
        if (!o.held && in_zone(o)) {
            was_in_zone.set(r, true);
            out_frames.erase(r);
            if (!zone_since.contains(r)) zone_since.set(r, now);
            // only on a Vietnamese layout read: a vehicle entering the zone far away has only cut / noisy reads
            // by then ("9A179"); it waits for a better one until it leaves the zone / is lost
            double after_s = early_for(r.cls).decide_after_s;
            if (after_s > 0 && pending(r) && best_read.at(r).good && now - zone_since.at(r) >= after_s) decide(r);
        } else if (polygon && !o.held && was_in_zone.get_or(r, false) && pending(r)) {
            int n = out_frames.get_or(r, 0) + 1;
            out_frames.set(r, n);
            if (n >= exit_frames) decide(r);  // left the zone: no more reads will come
        }
        if (decided.contains(r)) {
            auto e = maybe_fire(r, ts_ms, now);
            events.insert(events.end(), e.begin(), e.end());
            // a reported vehicle still in the picture keeps its plate "just reported": a later track of it that does
            // not link (gap > link_s, decided vehicles take no new tracks) is deduped for dedupe_s after the vehicle
            // was last seen, not after its event (Python: after the event - a car in a 60 s queue fired twice)
            if (fired.contains(r)) touch_plate(py_str(get_or_null(*decided.get(r), "plate")), now);
        }
    }
    auto e = decide_lost(ts_ms, now);
    events.insert(events.end(), e.begin(), e.end());
    return events;
}

std::vector<Event> PlateRecognition::decide_lost(long long ts_ms, double now) {
    std::vector<Event> events;
    std::vector<TrackKey> pend;
    for (const auto& [r, _] : best_read)
        if (pending(r)) pend.push_back(r);
    for (const auto& r : pend) {
        if (!pending(r)) continue;  // linked / decided meanwhile (Python: KeyError-free)
        double last = last_seen_of(r);
        if (now - last >= lost_s && was_in_zone.get_or(r, !polygon)) {
            decide(r);
            auto e = maybe_fire(r, ts_ms, now, true);
            events.insert(events.end(), e.begin(), e.end());
        }
    }
    return events;
}

std::vector<Event> PlateRecognition::on_track_gone(const TrackKey& key, long long ts_ms) {
    TrackKey r = root(key);
    double now = static_cast<double>(ts_ms) / 1000.0;
    for (const auto& m : members_of(r))
        if (m != key && now - seen.get_or(m, -1e18) <= track_gc_s) return {};  // another track still alive
    if (pending(r)) decide(r);               // gone undecided: the best read so far
    return maybe_fire(r, ts_ms, now, true);  // also a vehicle decided by its last read (no frame came after it)
}

std::vector<Obj> PlateRecognition::candidates(double now, const std::vector<Obj>& objs) {
    for (const Obj& o : objs)
        if (classes.count(o.cls)) present_t.set(o.key(), now);
    return Rule::candidates(now, objs);
}

std::vector<Event> PlateRecognition::gc(double now, long long ts_ms) {
    auto events = Rule::gc(now, ts_ms);
    // labels (C3 bound): a plate label also goes to tracks that are no candidate (a read of a low-score box decides
    // its vehicle) or already gone (decided at the GC of the vehicle's last track). Python keeps those labels for
    // ever; here they go once the track has not been in a frame for track_gc_s (the LiveView shows the same).
    present_t.erase_if([&](const TrackKey&, double t) { return now - t > track_gc_s; });
    for (auto it = labels.begin(); it != labels.end();) {
        if (!seen.contains(it->first) && !present_t.contains(it->first))
            it = labels.erase(it);
        else
            ++it;
    }
    std::set<TrackKey> live;
    for (const auto& [k, _] : seen) live.insert(root(k));
    drop_vehicles(&live);
    members.erase_if([&](const TrackKey& r, const std::set<TrackKey>& ms) {
        if (live.count(r)) return false;
        for (const auto& m : ms) alias.erase(m);
        return true;
    });
    shots.erase_if([&](const TrackKey& r, const std::string& req) {
        if (live.count(r)) return false;
        shot_discard.push_back(req);
        return true;
    });
    if (plate_last.size() > 256) plate_last.erase_if([&](const std::string&, double t) { return !(now - t < dedupe_s); });
    while (plate_last.size() > max_plate_last) plate_last.erase(plate_last.begin());
    return events;
}

}  // namespace aibox
