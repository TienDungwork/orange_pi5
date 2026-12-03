#include "vehicle_aioc.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <mutex>
#include <utility>

#include "camera_rules.hpp"  // class_label
#include "plates.hpp"        // format_plate

namespace aibox {

static const char* LOGN = "aibox.aioc";

using aioc::Box;

bool aioc_logic(const json& cfg) {
    const json l = get_or_null(cfg, "logic");
    if (l.is_string()) {
        if (l == "aioc") return true;
        if (l == "legacy") return false;
    }
    const char* env = std::getenv("AIBOX_VEHICLE_LOGIC");
    return env && std::string(env) == "aioc";
}

namespace {

std::mutex reg_mu;
std::map<std::string, std::weak_ptr<VehicleModule>>& registry() {
    static std::map<std::string, std::weak_ptr<VehicleModule>> r;
    return r;
}

// even-odd ray casting of the reference (utils/geometry.cpp pointInPolygon), normalized coordinates
bool point_in_polygon(const Point& p, const Polygon& poly) {
    if (poly.size() < 3) return false;
    bool inside = false;
    for (size_t i = 0, j = poly.size() - 1; i < poly.size(); j = i++) {
        const Point& a = poly[i];
        const Point& b = poly[j];
        if ((a.y > p.y) == (b.y > p.y)) continue;
        const double dy = b.y - a.y;
        if (dy == 0.0) continue;
        const double x_cross = (b.x - a.x) * (p.y - a.y) / dy + a.x;
        if (p.x < x_cross) inside = !inside;
    }
    return inside;
}

std::optional<Point> point_of(const json& v) {
    if (v.is_object()) {
        auto x = py_float(get_or_null(v, "x")), y = py_float(get_or_null(v, "y"));
        if (x && y && std::isfinite(*x) && std::isfinite(*y)) return Point{*x, *y};
    } else if (v.is_array() && v.size() >= 2) {
        auto x = py_float(v[0]), y = py_float(v[1]);
        if (x && y && std::isfinite(*x) && std::isfinite(*y)) return Point{*x, *y};
    }
    return std::nullopt;
}

// line + arrow from a rule config: config.line (2 points), arrow = config.arrow / direction_point / point {x, y}, or
// config.direction "a_to_b" (towards the side where geometry side() > 0) / "b_to_a"
std::optional<aioc::DirectionLine> line_with_arrow(const json& cfg, const std::string& name) {
    auto ln = line_or_none(get_or_null(cfg, "line"));
    if (!ln) return std::nullopt;
    std::optional<Point> arrow;
    for (const char* k : {"arrow", "direction_point", "point"}) {
        arrow = point_of(get_or_null(cfg, k));
        if (arrow) break;
    }
    if (!arrow) {
        const json d = get_or_null(cfg, "direction");
        if (d.is_string() && (d == "a_to_b" || d == "b_to_a")) {
            // a point on the wanted side: the midpoint pushed along the normal (-dy, dx) (side() > 0 there)
            const double dx = ln->second.x - ln->first.x, dy = ln->second.y - ln->first.y;
            const double mx = (ln->first.x + ln->second.x) / 2, my = (ln->first.y + ln->second.y) / 2;
            const double s = d == "a_to_b" ? 1.0 : -1.0;
            arrow = Point{mx - s * dy, my + s * dx};
        }
    }
    return aioc::makeDirectionLine(name, ln->first, ln->second, arrow, true);
}

double clampd(double v, double lo, double hi) { return std::max(lo, std::min(v, hi)); }

std::string upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

bool helmet_code(const std::string& code) { return code == aioc::kNoHelmet || code == aioc::kOverloadPassenger; }

}  // namespace

// ------------------------------------------------------------------ rules
AiocRule::AiocRule(const json& rule, std::shared_ptr<RuleContext> c, const RuleTypeInfo& inf)
    : Rule(rule, std::move(c), inf) {
    classes = {"car", "motorbike", "bus", "truck"};  // the 4-class detector (2-class boxes: car / motorbike only)
    track_gc_s = 10.0;
}

AiocRule::~AiocRule() {
    if (module_) module_->detach(this);
}

std::vector<Obj> AiocRule::candidates(double now, const std::vector<Obj>& objs) {
    objs_ = objs;
    return Rule::candidates(now, objs);
}

std::vector<Event> AiocRule::on_frame(long long ts_ms, double, const std::vector<Obj>&) {
    module_->frame(this, ts_ms, objs_);
    return std::exchange(outbox, {});
}

std::vector<Event> AiocRule::on_attr(const Attr& a, long long ts_ms, double) {
    module_->attr(this, a, ts_ms);
    return std::exchange(outbox, {});
}

void AiocRule::set_shot(const TrackKey& key, const std::string& req, long long ts, const json&,
                        const std::optional<TrackKey>&) {
    module_->set_shot(this, key, req, ts);
}

void AiocRule::set_frame_size(int w, int h) { module_->set_frame_size(w, h); }

void AiocRule::reset() {
    Rule::reset();
    outbox.clear();
}

size_t AiocRule::state_size() const { return Rule::state_size() + outbox.size() + module_->state_size(); }

AiocPlate::AiocPlate(const json& rule, std::shared_ptr<RuleContext> c)
    : AiocRule(rule, std::move(c), *rule_type("plate_recognition")) {
    send_mode = cfg_int("send_mode", 2);
    max_recognize_times = std::max(1, cfg_int("max_recognize_times", 25));
    early_agree = std::max(0, cfg_int("early_agree", 3));
    min_plate_chars = std::max(0, cfg_int("min_plate_chars", 5));
    module_ = VehicleModule::attach(camera_id, this);
}

std::optional<std::set<TrackKey>> AiocPlate::plate_tracks(const std::vector<Obj>& objs) {
    return module_->plate_tracks(objs);
}

AiocDirectionLine::AiocDirectionLine(const json& rule, std::shared_ptr<RuleContext> c)
    : AiocRule(rule, std::move(c), *rule_type("direction_line")) {
    label = upper(py_str(get_or_null(cfg, "label")));
    if (label != "IN" && label != "OUT") label = "IN";
    dline = line_with_arrow(cfg, label);
    if (dline) line = Line{dline->p1, dline->p2};
    module_ = VehicleModule::attach(camera_id, this);
}

json AiocDirectionLine::shapes() const {
    if (!line) return json::array();
    return json::array({{{"points", points_json({line->first, line->second})},
                         {"label", name + " · " + (label == "IN" ? "Vào" : "Ra")},
                         {"color", ZONE_COLOR},
                         {"rule_id", id},
                         {"type", type}}});
}

AiocWrongWay::AiocWrongWay(const json& rule, std::shared_ptr<RuleContext> c)
    : AiocRule(rule, std::move(c), *rule_type("wrong_way")) {
    dline = line_with_arrow(cfg, "REVERSE_DIRECTION");
    if (dline) line = Line{dline->p1, dline->p2};
    module_ = VehicleModule::attach(camera_id, this);
}

json AiocWrongWay::shapes() const {
    if (!line) return json::array();
    return json::array({{{"points", points_json({line->first, line->second})},
                         {"label", name},
                         {"color", violating.empty() ? ZONE_COLOR : ALERT_COLOR},
                         {"rule_id", id},
                         {"type", type}}});
}

AiocHelmet::AiocHelmet(const json& rule, std::shared_ptr<RuleContext> c, const char* t)
    : AiocRule(rule, std::move(c), *rule_type(t)) {
    module_ = VehicleModule::attach(camera_id, this);
}

// ------------------------------------------------------------------ module: membership
VehicleModule::VehicleModule(std::string camera_id) : camera_id_(std::move(camera_id)) {}

std::shared_ptr<VehicleModule> VehicleModule::attach(const std::string& camera_id, AiocRule* rule) {
    std::lock_guard<std::mutex> lk(reg_mu);
    auto& w = registry()[camera_id];
    auto m = w.lock();
    if (!m) {
        m = std::make_shared<VehicleModule>(camera_id);
        w = m;
    }
    m->members_.push_back(rule);
    m->members_dirty_ = true;
    return m;
}

void VehicleModule::detach(AiocRule* rule) {
    std::lock_guard<std::mutex> lk(reg_mu);
    members_.erase(std::remove(members_.begin(), members_.end(), rule), members_.end());
    attr_round_.erase(rule);
    members_dirty_ = true;
    if (plate_rule_ == rule) plate_rule_ = nullptr;
    if (cur_caller_ == rule) cur_caller_ = nullptr;
    pending_shots_.clear();
}

void VehicleModule::sync_members() {
    if (!members_dirty_) return;
    members_dirty_ = false;
    plate_rule_ = nullptr;
    plate_zones_.clear();
    std::vector<aioc::DirectionLine> dirs;
    reverse_lines_.clear();
    std::set<std::string> codes;
    for (AiocRule* r : members_) {
        if (auto* p = dynamic_cast<AiocPlate*>(r)) {
            if (!plate_rule_) plate_rule_ = p;
            if (p->polygon) plate_zones_.push_back(*p->polygon);
        } else if (dynamic_cast<AiocDirectionLine*>(r)) {
            if (r->dline) dirs.push_back(*r->dline);
        } else if (dynamic_cast<AiocWrongWay*>(r)) {
            if (r->dline && r->dline->has_direction) reverse_lines_.push_back(*r->dline);
            codes.insert(aioc::kWrongWay);
        } else if (r->type == "no_helmet") {
            codes.insert(aioc::kNoHelmet);
        } else if (r->type == "overload_passenger") {
            codes.insert(aioc::kOverloadPassenger);
        }
    }
    ++lines_version_;
    direction_.setLines(std::move(dirs));
    policy_.set(std::move(codes));
    aioc::PlateConfig pc;
    if (plate_rule_) {
        pc.send_mode = plate_rule_->send_mode;
        pc.max_recognize_times = plate_rule_->max_recognize_times;
        pc.early_agree = plate_rule_->early_agree;
        pc.min_plate_chars = plate_rule_->min_plate_chars;
    }
    if (!plates_ || pc.send_mode != plate_cfg_.send_mode || pc.max_recognize_times != plate_cfg_.max_recognize_times ||
        pc.early_agree != plate_cfg_.early_agree || pc.min_plate_chars != plate_cfg_.min_plate_chars) {
        plate_cfg_ = pc;
        plates_ = std::make_unique<aioc::PlateRecognizer>(plate_cfg_);
        pending_emit_.clear();
    }
}

AiocRule* VehicleModule::owner_of(const std::string& code) const {
    const char* t = code == aioc::kNoHelmet             ? "no_helmet"
                    : code == aioc::kOverloadPassenger ? "overload_passenger"
                    : code == aioc::kWrongWay          ? "wrong_way"
                                                       : "plate_recognition";
    for (AiocRule* r : members_)
        if (r->type == t) return r;
    return nullptr;
}

void VehicleModule::set_frame_size(int w, int h) {
    std::lock_guard<std::mutex> lk(reg_mu);
    if (w > 0 && h > 0) {
        frame_w_ = w;
        frame_h_ = h;
    }
}

void VehicleModule::reset() {
    std::lock_guard<std::mutex> lk(reg_mu);
    for (auto& [t, b] : banks_) {
        for (auto& [k, ts] : b.text_shots) discard(ts.shot);
        if (b.presence) discard(*b.presence);
        if (b.code_shot) discard(*b.code_shot);
        if (b.evidence) discard(b.evidence->shot);
    }
    banks_.clear();
    parked_.clear();
    pending_emit_.clear();
    plates_.reset();
    members_dirty_ = true;
}

size_t VehicleModule::state_size() const {
    return banks_.size() + parked_.size() + pending_emit_.size() + pending_shots_.size() +
           (plates_ ? plates_->trackCount() + plates_->dedupSize() : 0) + direction_.size() + tracker_.size() +
           store_.size();
}

// ------------------------------------------------------------------ geometry
Box VehicleModule::px_box(const Obj& o) const {
    const double W = frame_w_, H = frame_h_;
    if (o.raw) {
        const auto& r = *o.raw;
        return {r[0] * W, r[1] * H, (r[0] + r[2]) * W, (r[1] + r[3]) * H};
    }
    return {o.x * W, o.y * H, (o.x + o.w) * W, (o.y + o.h) * H};
}

Box VehicleModule::px_box_json(const json& b) const {
    const double W = frame_w_, H = frame_h_;
    if (b.is_array() && b.size() >= 4)
        return {py_float(b[0]).value_or(0) * W, py_float(b[1]).value_or(0) * H, py_float(b[2]).value_or(0) * W,
                py_float(b[3]).value_or(0) * H};
    if (b.is_object()) {
        const double x = py_float(get_or_null(b, "x")).value_or(0), y = py_float(get_or_null(b, "y")).value_or(0);
        const double w = py_float(get_or_null(b, "w")).value_or(0), h = py_float(get_or_null(b, "h")).value_or(0);
        return {x * W, y * H, (x + w) * W, (y + h) * H};
    }
    return {};
}

int VehicleModule::voted_class(uint64_t id) const {
    if (plates_)
        if (const auto* st = plates_->track(id); st && st->votedCls() >= 0) return st->votedCls();
    const int v = tracker_.votedClass(id);
    if (v >= 0) return v;
    auto it = banks_.find(static_cast<int>(id));
    return it == banks_.end() ? -1 : aioc::class_id(it->second.last.cls);
}

std::optional<std::set<TrackKey>> VehicleModule::plate_tracks(const std::vector<Obj>& objs) const {
    std::lock_guard<std::mutex> lk(reg_mu);
    std::set<TrackKey> out;
    if (!plates_) return out;
    for (const Obj& o : objs)
        if (aioc::class_id(o.cls) >= 0 && o.track >= 0 && plates_->canOcr(static_cast<uint64_t>(o.track)))
            out.insert(o.key());
    return out;
}

// ------------------------------------------------------------------ module: frames
void VehicleModule::frame(AiocRule* caller, long long ts_ms, const std::vector<Obj>& objs) {
    std::lock_guard<std::mutex> lk(reg_mu);
    if (ts_ms != last_frame_ts_) {
        last_frame_ts_ = ts_ms;
        pending_shots_.clear();  // wants of the previous message the core did not snap (images off)
        sync_members();
        process_frame(caller, ts_ms, objs);
    }
    drain_discards(caller);
}

void VehicleModule::process_frame(AiocRule* caller, long long ts_ms, const std::vector<Obj>& objs) {
    cur_caller_ = caller;
    const double now = static_cast<double>(ts_ms) / 1000.0;
    const double W = frame_w_, H = frame_h_;
    tracker_.syncLanes(reverse_lines_, lines_version_, W, H);
    const bool plate_on = plate_rule_ != nullptr;
    const bool want_presence = plate_cfg_.send_mode == 2 || !policy_.codes.empty();
    for (const Obj& o : objs) {
        const int cid = aioc::class_id(o.cls);
        if (cid < 0 || o.track < 0) continue;
        const uint64_t id = static_cast<uint64_t>(o.track);
        int det = o.dcls ? aioc::class_id(*o.dcls) : cid;
        if (det < 0) det = cid;
        const Box box = px_box(o);
        Box padded = box;
        padded.y2 += vehicle_bottom_pad;
        padded = {clampd(padded.x1, 0, W), clampd(padded.y1, 0, H), clampd(padded.x2, 0, W), clampd(padded.y2, 0, H)};
        const Point anchor{(padded.x1 + padded.x2) / 2.0, padded.y2 - padded.height() * anchor_bottom_ratio};
        bool in_zone = plate_zones_.empty();  // no PLATE polygon drawn: the whole frame
        for (const Polygon& z : plate_zones_)
            if (point_in_polygon({anchor.x / W, anchor.y / H}, z)) {
                in_zone = true;
                break;
            }
        TrackBank& bank = banks_[o.track];
        bank.last = o;
        bank.last_seen = now;
        if (in_zone && bank.zone_since < 0) bank.zone_since = now;
        // presence frame: in the zone for a while without a read (its event would be UNKOWN, or a violation without
        // a plate) - snapped now, while it is in view, again when it came markedly closer
        if (plate_on && in_zone && !o.held && want_presence && bank.text_shots.empty() &&
            bank.presence_reqs < max_presence_shots && now - bank.zone_since >= presence_after_s &&
            now - bank.last_presence_req >= presence_gap_s) {
            const double area = box.width() * box.height();
            if (bank.presence_reqs == 0 || area >= presence_grow * bank.presence_area) {
                bank.presence_area = area;
                bank.last_presence_req = now;
                ++bank.presence_reqs;
                want_shot(o.track, Want::Presence);
            }
        }
        if (plate_on) plates_->observeVehicle(id, det, o.conf, in_zone, now);
        direction_.update(id, anchor, W, H, now);
        tracker_.observe(id, det, o.conf, now);
        tracker_.observeLane(id, box, now);
        tracker_.markZone(id, in_zone);
    }
    after(ts_ms, now);
}

void VehicleModule::after(long long ts_ms, double now) {
    if (plates_) plates_->finalizeMissed(now);
    std::vector<aioc::ViolationUpdate> ups;
    std::vector<uint64_t> gone;
    tracker_.collect(now, &ups, &gone);
    for (aioc::ViolationUpdate& u : ups) {
        const std::vector<std::string> codes = u.codes;
        store_.put(u.track_id, std::move(u.codes), now, u.hold_s, u.riders, u.want_shot);
        if (u.refresh) continue;
        if (!codes.empty())
            LOGI(LOGN, "camera %s track %llu: violation %s (riders %d)", camera_id_.c_str(),
                 static_cast<unsigned long long>(u.track_id), codes.front().c_str(), u.riders);
        // the frame of the decision, while the vehicle is still in view (WRONG_WAY: it just crossed the line)
        auto bi = banks_.find(static_cast<int>(u.track_id));
        if (!codes.empty() && bi != banks_.end() && !bi->second.code_shot && now - bi->second.last_seen < 0.5 &&
            !(bi->second.evidence && std::all_of(codes.begin(), codes.end(), helmet_code)))
            want_shot(static_cast<int>(u.track_id), Want::Code);
        for (const std::string& code : codes) {  // path C: decided after the plate event was sent
            aioc::PlatePayload p;
            if (!store_.claimLate(u.track_id, code, &p)) continue;
            std::optional<std::string> shot = pick_shot(static_cast<int>(u.track_id), code, "");
            if (!shot && !p.plate_shot.empty()) shot = p.plate_shot;  // the plate event's frame (events cache it)
            send(owner_of(code), ts_ms, u.track_id, p, code, shot);
        }
    }
    for (uint64_t g : gone) store_.onTrackGone(g);
    emit_ready(ts_ms, now);
    emit_parked(ts_ms, now);
    refresh_labels();
    if (now - last_cleanup_ >= 1.0 || now < last_cleanup_) {
        last_cleanup_ = now;
        cleanup(now);
    }
}

void VehicleModule::refresh_labels() {
    // LiveView: the final plate on the vehicle's box; violators red on their function
    for (AiocRule* r : members_) r->violating.clear();
    for (uint64_t id : store_.tracks()) {
        auto bi = banks_.find(static_cast<int>(id));
        if (bi == banks_.end() || bi->second.last.track < 0) continue;
        for (const std::string& code : store_.codesOf(id))
            if (AiocRule* r = owner_of(code)) r->violating.insert(bi->second.last.key());
    }
    if (!plate_rule_ || !plates_) return;
    // the decided plate, or before the decision the valid plate the reads point to so far, with " ?" (2026-11-25)
    for (auto& [track, b] : banks_) {
        if (b.final_label || b.last.track < 0) continue;
        const auto* st = plates_->track(static_cast<uint64_t>(track));
        if (!st) continue;
        std::string label;
        if (st->hasFinalPlate()) {
            b.final_label = true;
            if (st->plate().empty()) continue;
            label = aioc::isPlateValid(st->plate()) ? format_plate(st->plate()) : st->plate() + " ?";
        } else {
            const std::string p = st->provisionalPlate();
            if (p.empty()) continue;
            label = format_plate(p) + " ?";
        }
        if (label == b.labelled) continue;
        b.labelled = std::move(label);
        plate_rule_->labels[b.last.key()] = b.labelled;
    }
}

// ------------------------------------------------------------------ module: attrs
void VehicleModule::attr(AiocRule* caller, const Attr& a, long long ts_ms) {
    std::lock_guard<std::mutex> lk(reg_mu);
    if (attr_round_.count(caller)) attr_round_.clear();  // a new attr: the rules are called once per attr
    const bool first = attr_round_.empty();
    attr_round_.insert(caller);
    if (first) {
        pending_shots_.clear();
        sync_members();
        cur_caller_ = caller;
        const double now = static_cast<double>(ts_ms) / 1000.0;
        if (a.kind == "plate") {
            if (plates_ && plate_rule_) on_plate(a, now);
        } else if (a.kind == "helmet") {
            on_helmet(a, now);
        } else if (a.kind == "helmet_window") {
            if (a.track >= 0) tracker_.onWindowClosed(static_cast<uint64_t>(a.track), now);
        } else if (a.kind == "vehicle_attr") {
            on_vehicle_attr(a);
        }
    }
    drain_discards(caller);
}

void VehicleModule::on_plate(const Attr& a, double now) {
    if (a.track < 0 || !a.text) return;
    const uint64_t id = static_cast<uint64_t>(a.track);
    const std::string raw = upper(*a.text);
    if (raw.empty()) return;
    const double char_conf = py_float(get_or_null(a.raw, "char_conf")).value_or(a.conf.value_or(0.0));
    aioc::CharSequence chars;
    const json cj = get_or_null(a.raw, "chars");
    if (cj.is_array() && !cj.empty()) {
        for (const json& c : cj) {
            const std::string t = py_str(get_or_null(c, "c"));
            if (t.empty() || t == "None") continue;
            chars.push_back({upper(t), py_float(get_or_null(c, "conf")).value_or(char_conf)});
        }
    } else {
        for (char c : raw) chars.push_back({std::string(1, c), char_conf});
    }
    if (chars.empty()) return;
    TrackBank& bank = banks_[a.track];
    Box vb = px_box_json(get_or_null(a.raw, "vbox"));
    if (vb.width() <= 0 || vb.height() <= 0) vb = px_box(bank.last);
    const double sample_area = std::max(0.0, vb.width()) * std::max(0.0, vb.height() + vehicle_bottom_pad);
    const double plate_area = std::max(0.0, py_float(get_or_null(a.raw, "area")).value_or(0.0));
    const aioc::PlateOcrStatus st = plates_->addOcrReading(id, chars, raw, now, char_conf, sample_area, plate_area);
    if (!aioc::plateOcrAccepted(st)) return;
    // plate crop bank: the best crop per read text (larger plate, then conf)
    if (a.jpg && !a.jpg->empty()) {
        const aioc::CropScore cand = plates_->lastCropCandidate(id);
        Crop& c = bank.crops[raw];
        if (c.jpg.empty() || aioc::cropScoreBetter(cand, c.score)) {
            c.jpg = *a.jpg;
            c.score = cand;
            const json pc = get_or_null(a.raw, "plate_color");
            c.plate_color = pc.is_string() ? upper(pc.get<std::string>()) : std::string();
        }
        if (bank.crops.size() > 8) {  // bound: drop the weakest crop
            auto worst = bank.crops.begin();
            for (auto it = bank.crops.begin(); it != bank.crops.end(); ++it)
                if (aioc::cropScoreBetter(worst->second.score, it->second.score)) worst = it;
            if (worst->first != raw) bank.crops.erase(worst);
        }
    }
    // vehicle image: a better sample for this text (nearest vehicle), the finalize frame always
    const bool is_final = aioc::plateOcrJustFinal(st);
    if ((aioc::plateOcrBetterSnapshot(st) || is_final) && bank.vehicle_reqs < max_vehicle_shots &&
        (is_final || now - bank.last_vehicle_req >= vehicle_shot_gap_s)) {
        bank.last_vehicle_req = now;
        ++bank.vehicle_reqs;
        want_shot(a.track, Want::Vehicle, raw, false, 0.0, aioc::SnapshotScore{char_conf, sample_area});
    }
}

void VehicleModule::on_helmet(const Attr& a, double now) {
    if (a.track < 0) return;
    const uint64_t id = static_cast<uint64_t>(a.track);
    tracker_.onSample(id, now);
    const json bike = get_or_null(a.raw, "bike");
    if (bike.is_string() && bike != "good") return;  // the bike filter dropped this sample (reference: proxy removed)
    std::vector<Box> vehicles;
    Box vb = px_box_json(get_or_null(a.raw, "vbox"));
    if (vb.width() <= 0 || vb.height() <= 0) {
        auto bi = banks_.find(a.track);
        if (bi == banks_.end()) return;
        vb = px_box(bi->second.last);
    }
    vehicles.push_back(vb);
    const json others = get_or_null(a.raw, "others");
    if (others.is_array())
        for (const json& o : others) {
            Box b = px_box_json(get_or_null(o, "box"));
            if (b.width() > 0 && b.height() > 0) vehicles.push_back(b);
        }
    std::vector<aioc::HeadDet> heads;
    const json hs = get_or_null(a.raw, "heads");
    if (hs.is_array())
        for (const json& h : hs) {
            const double conf = py_float(get_or_null(h, "conf")).value_or(0.0);
            if (conf < aioc::kRiderHeadMinConf) continue;
            const std::string cls = py_str(get_or_null(h, "cls"));
            aioc::HeadDet d;
            d.box = px_box_json(get_or_null(h, "box"));
            if (d.box.width() <= 0 || d.box.height() <= 0) continue;
            d.conf = conf;
            d.cls = cls == "helmet" ? 0 : cls == "no_helmet" ? 1 : 2;
            d.no_helmet = d.cls == 1 && conf >= aioc::kNoHelmetMinConf;
            d.certain = d.cls != 2;
            d.sources = {0};
            heads.push_back(std::move(d));
        }
    aioc::dedupHeads(&heads);
    std::vector<int> owner;
    aioc::assignHeads(heads, vehicles, &owner);
    bool no_helmet = false;
    for (size_t i = 0; i < heads.size(); ++i)
        if (owner[i] == 0 && heads[i].no_helmet) no_helmet = true;
    const aioc::RiderCount riders = aioc::countRiders(heads, owner, 0, aioc::vehicleOverlapped(vehicles, 0), vb);
    tracker_.observeHelmet(id, no_helmet, riders, vb.height());
    const bool over = riders.clean && riders.people >= aioc::kRiderOverloadCount;
    if (!over && !no_helmet) return;
    // evidence frame: an overload sample over a no-helmet one, then the larger box
    auto bi = banks_.find(a.track);
    if (bi == banks_.end()) return;
    const auto& ev = bi->second.evidence;
    if (!ev || (over && !ev->over) || (over == ev->over && vb.height() > ev->box_h))
        want_shot(a.track, Want::Evidence, {}, over, vb.height());
}

void VehicleModule::on_vehicle_attr(const Attr& a) {
    if (a.track < 0) return;
    attrs_seen_ = true;
    TrackBank& bank = banks_[a.track];
    auto field = [&](const char* k, const char* kc) -> std::optional<std::string> {
        const json v = get_or_null(a.raw, k);
        const double c = py_float(get_or_null(a.raw, kc)).value_or(1.0);
        if (!v.is_string() || v.get<std::string>().empty() || c < attr_conf_min) return std::nullopt;
        return v.get<std::string>();
    };
    if (auto b = field("brand", "brand_conf")) bank.attrs.brand = *b == "chevrolet" ? "Chevrolet" : *b;
    if (auto c = field("color", "color_conf")) bank.attrs.color = *c;
    if (auto s = field("seat", "seat_conf")) {
        const int n = std::atoi(s->c_str());
        if (n > 0) bank.attrs.seats = n;
    }
    bank.attrs.any = true;
}

// ------------------------------------------------------------------ module: shots
void VehicleModule::want_shot(int track, Want what, const std::string& key, bool over, double box_h,
                              aioc::SnapshotScore score) {
    if (!cur_caller_) return;
    TrackBank& bank = banks_[track];
    cur_caller_->shot_wanted.push_back(bank.last.track >= 0 && !bank.last.cls.empty() ? bank.last.key()
                                                                                       : TrackKey{"car", track});
    pending_shots_.push_back({track, what, key, over, box_h, score});
}

void VehicleModule::set_shot(AiocRule*, const TrackKey& key, const std::string& req, long long ts) {
    std::lock_guard<std::mutex> lk(reg_mu);
    auto it = std::find_if(pending_shots_.begin(), pending_shots_.end(),
                           [&](const PendingShot& p) { return p.track == key.track; });
    if (it == pending_shots_.end()) {
        discards_.push_back(req);
        return;
    }
    const PendingShot p = *it;
    pending_shots_.erase(it);
    TrackBank& bank = banks_[p.track];
    Shot s{req, ts, false};
    if (p.what == Want::Evidence) {
        if (bank.evidence) discard(bank.evidence->shot);
        bank.evidence = Evidence{s, p.over, p.box_h, static_cast<double>(ts) / 1000.0};
        return;
    }
    if (p.what == Want::Presence) {
        if (bank.presence) discard(*bank.presence);
        bank.presence = s;
        return;
    }
    if (p.what == Want::Code) {
        if (bank.code_shot && !bank.code_shot->used) {  // the first decision frame stays
            discards_.push_back(req);
            return;
        }
        bank.code_shot = s;
        return;
    }
    // the best frame of this read text (a later, better sample replaces it); at most max_kept_texts texts
    auto& slot = bank.text_shots[p.key];
    discard(slot.shot);
    slot.shot = s;
    slot.score = p.score;
    while (bank.text_shots.size() > max_kept_texts) {
        auto worst = bank.text_shots.end();
        for (auto jt = bank.text_shots.begin(); jt != bank.text_shots.end(); ++jt)
            if (jt->first != p.key &&
                (worst == bank.text_shots.end() || aioc::snapshotScoreBetter(worst->second.score, jt->second.score)))
                worst = jt;
        if (worst == bank.text_shots.end()) break;
        discard(worst->second.shot);
        bank.text_shots.erase(worst);
    }
}

bool VehicleModule::has_frame(const TrackBank& b) const {
    for (const auto& [k, ts] : b.text_shots)
        if (!ts.shot.req.empty()) return true;
    return b.presence || b.code_shot || b.evidence;
}

std::optional<std::string> VehicleModule::pick_shot(int track, const std::string& code, const std::string& snapshot_key) {
    auto bi = banks_.find(track);
    if (bi == banks_.end()) return std::nullopt;
    TrackBank& b = bi->second;
    auto take = [](Shot& s) {
        s.used = true;
        return std::optional<std::string>(s.req);
    };
    if (helmet_code(code) && b.evidence && !b.evidence->shot.req.empty()) return take(b.evidence->shot);
    if (!code.empty() && b.code_shot && !b.code_shot->req.empty()) return take(*b.code_shot);
    // the snapshot key's frame, else the best-scored read frame of a real text (reference pickSnapshot)
    auto it = b.text_shots.find(snapshot_key);
    if (it == b.text_shots.end() || it->second.shot.req.empty()) {
        it = b.text_shots.end();
        for (auto jt = b.text_shots.begin(); jt != b.text_shots.end(); ++jt)
            if (!jt->second.shot.req.empty() &&
                (it == b.text_shots.end() || aioc::snapshotScoreBetter(jt->second.score, it->second.score)))
                it = jt;
    }
    if (it != b.text_shots.end()) return take(it->second.shot);
    if (b.presence && !b.presence->req.empty()) return take(*b.presence);
    if (b.code_shot && !b.code_shot->req.empty()) return take(*b.code_shot);
    if (b.evidence && !b.evidence->shot.req.empty()) return take(b.evidence->shot);
    return std::nullopt;
}

void VehicleModule::discard(Shot& s) {
    if (!s.used && !s.req.empty()) discards_.push_back(s.req);
    s.used = true;
}

void VehicleModule::drain_discards(AiocRule* caller) {
    if (discards_.empty() || !caller) return;
    caller->shot_discard.insert(caller->shot_discard.end(), discards_.begin(), discards_.end());
    discards_.clear();
}

// ------------------------------------------------------------------ module: events
aioc::PlatePayload VehicleModule::payload_for(uint64_t id, const std::string& plate, int cls,
                                              const std::string& snapshot_key) {
    aioc::PlatePayload p;
    p.track_id = id;
    p.plate = plate;
    p.vehicle_cls = cls;
    p.direction = direction_.directionOf(id);
    p.rider_count = store_.ridersOf(id);
    auto bi = banks_.find(static_cast<int>(id));
    if (bi != banks_.end()) {
        TrackBank& b = bi->second;
        // crop: the snapshot key's crop, else the final text's, else the best one
        const Crop* crop = nullptr;
        auto pick = [&](const std::string& k) {
            auto it = b.crops.find(k);
            if (!crop && it != b.crops.end() && !it->second.jpg.empty()) crop = &it->second;
        };
        pick(snapshot_key);
        if (plates_)
            if (const auto* st = plates_->track(id)) pick(st->plate());
        for (const auto& [k, c] : b.crops)
            if (!c.jpg.empty() && (!crop || aioc::cropScoreBetter(c.score, crop->score))) crop = &c;
        if (crop && !plate.empty() && plate != aioc::kUnknownPlate) {  // UNKOWN: no plate was read, no crop / colour
            p.plate_jpg = crop->jpg;
            p.plate_color = crop->plate_color;
        }
        p.brand = b.attrs.brand;
        p.color = b.attrs.color;
        p.seats = b.attrs.seats;
    }
    if (cls == aioc::kClassMotorbike) {  // class defaults (reference vehicle_attrs.cpp)
        p.brand.reset();
        p.color.reset();
        p.seats = 2;
    } else if (cls == aioc::kClassTruck) {
        p.seats = 2;
    }
    return p;
}

void VehicleModule::send(AiocRule* owner, long long ts_ms, uint64_t id, const aioc::PlatePayload& p,
                         const std::string& code, std::optional<std::string> shot) {
    if (!owner) return;
    const int track = static_cast<int>(id);
    Obj o;
    auto bi = banks_.find(track);
    if (bi != banks_.end()) {
        o = bi->second.last;
        // the event's class = the voted class sent as vehicle_type (the last box's tracker class can differ: a
        // motorbike event with vehicle_type CAR showed two vehicle types)
        if (p.vehicle_cls >= 0) o.cls = aioc::class_name(p.vehicle_cls);
    } else {
        o.track = track;
        o.cls = p.vehicle_cls >= 0 ? aioc::class_name(p.vehicle_cls) : "car";
    }
    const bool has_plate = !p.plate.empty();
    std::string text;  // the plate as read (UNKOWN / X_unk -> no display formatting)
    if (has_plate) text = p.plate;
    const bool valid = has_plate && aioc::isPlateValid(p.plate);
    const std::string display = valid ? format_plate(p.plate) : text;
    auto opt = [](const std::optional<std::string>& v) { return v ? json(*v) : json(); };
    const char* vt = aioc::vehicle_type_code(p.vehicle_cls);
    json extra = {{"logic", "aioc"},
                  {"plate", has_plate ? json(text) : json()},
                  {"plate_display", has_plate ? json(display) : json()},
                  {"status", has_plate ? "DETECTED" : "NOT_DETECTED"},
                  {"valid", valid},
                  {"certain", valid},
                  {"plate_color", p.plate_color.empty() || !has_plate ? json() : json(p.plate_color)},
                  {"direction", p.direction.empty() ? json() : json(p.direction)},
                  {"vehicle_type", vt ? json(vt) : json()},
                  {"manufacturer", opt(p.brand)},
                  {"brand", opt(p.brand)},
                  {"color", opt(p.color)},
                  {"total_number_of_seats", p.seats ? json(*p.seats) : json()},
                  {"list", nullptr},
                  {"owner", nullptr}};
    if (plates_)
        if (const auto* st = plates_->track(id)) extra["reads"] = st->plateRecognizeCount();
    std::string title;
    if (code.empty()) {
        title = "Biển số: " + (has_plate ? display : std::string("không đọc được"));
    } else {
        json evd = json::object();
        if (code == aioc::kOverloadPassenger || code == aioc::kNoHelmet) evd["rider_count"] = p.rider_count;
        if (code == aioc::kOverloadPassenger) evd["max_riders"] = aioc::kRiderMaxLegal;
        if (code == aioc::kNoHelmet) evd["helmet_detected"] = false;
        extra["violation_type_code"] = code;
        extra["violation_evidence"] = evd;
        title = owner->title + (has_plate ? " · " + display : std::string());
    }
    Event ev = owner->make_event(ts_ms, &o, extra, title,
                                 has_plate ? std::optional<std::string>(display) : std::nullopt);
    ev.keys = {o.key()};
    ev.image_max_w = 1280;
    ev.own_attrs = true;
    if (shot && !shot->empty()) ev.shot = *shot;
    if (!p.plate_jpg.empty()) ev.plate_jpg = p.plate_jpg;
    LOGI(LOGN, "camera %s track %d: %s %s", camera_id_.c_str(), track, code.empty() ? "plate" : code.c_str(),
         has_plate ? text.c_str() : "-");
    owner->outbox.push_back(std::move(ev));
}

void VehicleModule::emit_ready(long long ts_ms, double now) {
    if (!plates_) return;
    std::vector<aioc::ReadyEmit> ready;
    plates_->collectReady(now, &ready);
    for (aioc::ReadyEmit& r : ready) {
        if (pending_emit_.count(r.track_id)) continue;
        double due = now;
        const bool wants_attrs = r.vehicle_cls == aioc::kClassCar || r.vehicle_cls == aioc::kClassBus ||
                                 r.vehicle_cls == aioc::kClassTruck;
        auto bi = banks_.find(static_cast<int>(r.track_id));
        if (attrs_seen_ && wants_attrs && (bi == banks_.end() || !bi->second.attrs.any)) due = now + attr_wait_s;
        pending_emit_[r.track_id] = {r, due};
    }
    for (auto it = pending_emit_.begin(); it != pending_emit_.end();) {
        const uint64_t id = it->first;
        auto bi = banks_.find(static_cast<int>(id));
        const bool attrs_in = bi != banks_.end() && bi->second.attrs.any;
        if (now < it->second.due && !attrs_in) {
            ++it;
            continue;
        }
        const aioc::ReadyEmit r = it->second.r;
        it = pending_emit_.erase(it);
        if (!plates_->commitEmit(id, r.plate, now)) continue;
        const int cls = r.vehicle_cls >= 0 ? r.vehicle_cls : voted_class(id);
        aioc::PlatePayload p = payload_for(id, r.plate, cls, r.snapshot_key);
        const std::optional<std::string> plate_shot = pick_shot(static_cast<int>(id), "", r.snapshot_key);
        p.plate_shot = plate_shot.value_or("");  // kept with the sent payload for late violations
        const std::vector<std::string> codes = store_.claimPlate(p, now);
        plates_->settleEmit(id, true);
        if (!codes.empty()) {  // path A: one message per code, no plain plate event
            if (!aioc::shouldEmitPlate(r.plate, plate_cfg_.send_mode)) continue;
            for (const std::string& code : codes)
                send(owner_of(code), ts_ms, id, p, code, pick_shot(static_cast<int>(id), code, r.snapshot_key));
        } else if (!store_.hasSentCode(id)) {  // a violation already sent (parked) suppresses the plate event
            send(plate_rule_, ts_ms, id, p, "", plate_shot);
        }
    }
}

void VehicleModule::emit_parked(long long ts_ms, double now) {
    for (uint64_t id : store_.tracks()) {
        const std::vector<std::string> unsent = store_.unsentCodes(id);
        const int track = static_cast<int>(id);
        if (unsent.empty()) {
            parked_.erase(track);
            continue;
        }
        auto [pit, created] = parked_.try_emplace(track);
        Parked& slot = pit->second;
        if (created) {
            slot.first_s = now;
            auto bi = banks_.find(track);
            // no frame of it yet: snap it now, while it is in view (the reference's forced urgent full)
            if (bi != banks_.end() && !has_frame(bi->second) && now - bi->second.last_seen < 0.5)
                want_shot(track, Want::Code);
        }
        if (!store_.holdReady(id, now) || pending_emit_.count(id)) continue;
        {  // a frame of it was just requested: it arrives right after this message
            auto bi = banks_.find(track);
            if (bi != banks_.end() && !has_frame(bi->second) && now - slot.first_s < 0.3) continue;
        }
        const bool needs_plate = plate_cfg_.send_mode != 2 ||
                                 std::any_of(unsent.begin(), unsent.end(), [](const std::string& c) { return c != aioc::kWrongWay; });
        if (needs_plate && plate_rule_) {
            const double wait = plates_ && plates_->plateEventPending(id) ? plate_wait_zone_s : plate_wait_s;
            if (now - slot.first_s < wait) continue;
        }
        parked_.erase(pit);
        // quirk 5: the voted class and the attributes known so far (the reference sends neither)
        aioc::PlatePayload p = payload_for(id, "", voted_class(id), "");
        const std::vector<std::string> codes = store_.claimPlate(p, now);
        if (!aioc::shouldEmitPlate("", plate_cfg_.send_mode)) continue;
        for (const std::string& code : codes) send(owner_of(code), ts_ms, id, p, code, pick_shot(track, code, ""));
    }
}

void VehicleModule::cleanup(double now) {
    if (plates_) plates_->cleanup(now);
    direction_.cleanup(now);
    store_.cleanup(now);
    for (auto it = banks_.begin(); it != banks_.end();) {
        TrackBank& b = it->second;
        const uint64_t id = static_cast<uint64_t>(it->first);
        const double idle = now - b.last_seen;
        const bool needed = store_.needsEvidence(id) || pending_emit_.count(id) || parked_.count(it->first) ||
                            (plates_ && plates_->hasTrack(id));
        if (b.evidence && now - b.evidence->at > bank_ttl_s) {
            discard(b.evidence->shot);
            b.evidence.reset();
        }
        if ((idle > 30.0 && !needed) || idle > bank_ttl_s) {
            for (auto& [k, ts] : b.text_shots) discard(ts.shot);
            if (b.presence) discard(*b.presence);
            if (b.code_shot) discard(*b.code_shot);
            if (b.evidence) discard(b.evidence->shot);
            if (plate_rule_) plate_rule_->labels.erase(b.last.key());
            it = banks_.erase(it);
        } else {
            ++it;
        }
    }
}

}  // namespace aibox
