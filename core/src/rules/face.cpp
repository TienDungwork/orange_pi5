#include "face.hpp"

#include <algorithm>
#include <cmath>

namespace aibox {

static const char* LOGN = "aibox.rules";

const std::vector<std::string> CATEGORIES = {"staff", "vip", "blacklist"};
const char* FaceVoting::STRANGER = "__stranger__";

std::pair<long, double> cosine_best(const std::vector<float>& vec, RuleContext& ctx) {
    const EmbMatrix& m = ctx.employee_matrix();
    if (m.size() == 0) return {-1, 0.0};
    double n2 = 0;
    for (float f : vec) n2 += static_cast<double>(f) * f;
    float n = to_f32(std::sqrt(n2));
    if (n == 0 || static_cast<int>(vec.size()) != m.dim) return {-1, 0.0};
    std::vector<float> v(vec.size());
    for (size_t i = 0; i < vec.size(); ++i) v[i] = vec[i] / n;
    long best_i = -1;
    float best_s = 0;
    for (size_t r = 0; r < m.size(); ++r) {
        const float* row = &m.rows[r * static_cast<size_t>(m.dim)];
        double s = 0;
        for (int k = 0; k < m.dim; ++k) s += static_cast<double>(row[k]) * v[static_cast<size_t>(k)];
        float sf = to_f32(s);
        if (best_i < 0 || sf > best_s) {  // np.argmax: the first maximum
            best_i = static_cast<long>(r);
            best_s = sf;
        }
    }
    return {static_cast<long>(m.owners[static_cast<size_t>(best_i)]), static_cast<double>(best_s)};
}

std::string category_of(const json& emp) {
    json c = get_or_null(emp, "category");
    std::string s = py_truthy(c) ? py_str(c) : "staff";
    return std::find(CATEGORIES.begin(), CATEGORIES.end(), s) != CATEGORIES.end() ? s : "staff";
}

// the employee fields an identity carries (the embeddings are not needed after the match)
static json slim_employee(const json& emp) {
    json out = json::object();
    for (const char* k : {"id", "name", "code", "department", "category"}) out[k] = get_or_null(emp, k);
    return out;
}

static std::string jstr(const json& d, const char* k) { return py_str(get_or_null(d, k)); }

// ---------------------------------------------------------------------------------------------- FaceVoting
FaceVoting::FaceVoting(const json& rule, std::shared_ptr<RuleContext> c, const RuleTypeInfo& inf)
    : Rule(rule, std::move(c), inf) {
    similarity = cfg_float("similarity", 0.5);
    min_votes = std::max(1, cfg_int("min_votes", 3));
    min_quality = cfg_float("min_quality", 0.3);
    fast_quality = cfg_float("fast_quality", 0.5);
    fast_margin = cfg_float("fast_margin", 0.1);
    min_stranger_votes = std::max(min_votes, cfg_int("min_stranger_votes", 3));
    min_stranger_span_s = std::max(0.0, cfg_float("min_stranger_span_s", 1.0));
    head_fast_quality = cfg_float("head_fast_quality", 0.0);
    head_stranger_votes = std::max(1, cfg_int("head_stranger_votes", 2));
    head_fast_margin = cfg_float("head_fast_margin", 0.0);
    // off by default (2026-10-22 owner: only registered people fire events)
    stranger_exit_s = std::max(0.0, cfg_float("stranger_exit_s", 0.0));
}

bool FaceVoting::may_fire_as(const TrackKey& key, const std::string& tag, const std::vector<std::string>& upgrade_from) const {
    static const std::set<std::string> none;
    auto it = fired_as.find(key);
    const std::set<std::string>& done = it == fired_as.end() ? none : it->second;
    if (done.count(tag)) return false;
    if (done.empty() || starts_with(tag, "blacklist")) return true;
    if (upgrade_from.empty()) return false;
    for (const auto& t : done)
        if (std::find(upgrade_from.begin(), upgrade_from.end(), t) == upgrade_from.end()) return false;
    return true;
}

std::string FaceVoting::ident_tag(const json& d) const {
    if (jstr(d, "status") != "known") return "stranger";
    return std::string(is_blacklist(&d) ? "blacklist:" : "known:") + jstr(d, "employee_id");
}

bool FaceVoting::is_blacklist(const json* d) {
    return d && py_truthy(*d) && jstr(*d, "status") == "known" && jstr(*d, "category") == "blacklist";
}

std::vector<Event> FaceVoting::on_attr(const Attr& a, long long ts_ms, double now) {
    if (a.kind != "face_emb" || a.vec.empty()) return {};
    TrackKey key{(a.cls && !a.cls->empty()) ? *a.cls : "person", a.track};
    auto [emp_i, sim] = cosine_best(a.vec, *ctx);
    const json* emp = emp_i >= 0 ? &ctx->employees[static_cast<size_t>(emp_i)] : nullptr;
    tries[key]++;
    auto lt = last_t.find(key);
    if (lt == last_t.end() || now > lt->second) last_t[key] = now;
    // the attr time is the face's frame (up to a face window older than the newest box): never move seen back
    auto si = seen.find(key);
    if (si == seen.end() || now > si->second) seen[key] = now;
    // a low-quality face (profile, blur) votes only as a clear known match, never as a stranger
    if (a.q && *a.q < min_quality && (!emp || sim < similarity + margin_for(key))) return {};
    std::string ident;
    if (emp && sim >= similarity) {
        ident = jstr(*emp, "id");
        auto& b = best[key];
        auto it = b.find(ident);
        if (it == b.end() || sim > it->second.second) b[ident] = {slim_employee(*emp), sim};
    } else {
        ident = STRANGER;
    }
    if (a.jpg && !a.jpg->empty()) {  // keep the crop of this identity's best face (the event image)
        FaceShot& sh = shots[key][ident];
        if (sh.jpg.empty() || sim >= sh.sim) sh = FaceShot{*a.jpg, (a.ts && *a.ts) ? *a.ts : ts_ms, sim};
    }
    auto trim = [](auto& v) {
        if (v.size() > 15) v.erase(v.begin(), v.end() - 15);  // sliding window
    };
    auto& vs = votes[key];
    vs.emplace_back(ident, sim);
    trim(vs);
    auto& q = qual[key];
    q.push_back(a.q ? *a.q : 1.0);
    trim(q);
    auto& vt = vote_t[key];
    vt.push_back(now);
    trim(vt);
    decide(key);
    return on_decision(key, ts_ms, now);
}

std::vector<Obj> FaceVoting::candidates(double now, const std::vector<Obj>& objs) {
    auto out = Rule::candidates(now, objs);
    for (const Obj& o : objs) {
        // every box of this rule's classes is remembered at any score: a decision (the best face of a 1 s window)
        // often comes when the box is held or below the score - its event then uses the last known box
        TrackKey k = o.key();
        if (decided.count(k) || votes.count(k) || classes.count(o.cls)) {
            seen[k] = now;
            boxes[k] = o;
            if (!o.held) last_t[k] = now;
            if (!o.held && polygon && in_zone(o)) zone_t[k] = now;
        }
    }
    return out;
}

void FaceVoting::attach_shot(Event& ev, const TrackKey& key, const json* d) const {
    auto it = shots.find(key);
    if (it == shots.end() || it->second.empty()) return;
    const FaceShot* pick = nullptr;
    if (d && d->is_object()) {
        std::string ident = jstr(*d, "status") == "known" ? jstr(*d, "employee_id") : std::string(STRANGER);
        auto si = it->second.find(ident);
        if (si != it->second.end()) pick = &si->second;
    }
    if (!pick)  // no crop of that identity (e.g. "unknown" before any decision): the newest face of the track
        for (const auto& kv : it->second)
            if (!pick || kv.second.ts > pick->ts) pick = &kv.second;
    ev.face_jpg = pick->jpg;
    ev.face_ts = pick->ts;
}

bool FaceVoting::zone_ok(const TrackKey& key, const Obj& o, double face_t) const {
    if (in_zone(o)) return true;
    auto it = zone_t.find(key);
    return it != zone_t.end() && it->second >= face_t - 0.5;
}

std::vector<Event> FaceVoting::gc(double now, long long ts_ms) {
    auto events = exit_strangers(now);
    auto more = Rule::gc(now, ts_ms);
    events.insert(events.end(), more.begin(), more.end());
    return events;
}

// head tracks gone for stranger_exit_s with faces embedded but no decision: a stranger (event with the last known
// box, at the time it was last seen)
std::vector<Event> FaceVoting::exit_strangers(double now) {
    std::vector<Event> events;
    if (stranger_exit_s <= 0) return events;
    std::vector<TrackKey> due;
    for (const auto& kv : tries) {
        const TrackKey& key = kv.first;
        if (key.cls != "head" || decided.count(key) || !boxes.count(key)) continue;
        auto lt = last_t.find(key);
        double last = lt == last_t.end() ? now : lt->second;
        if (now - last >= stranger_exit_s) due.push_back(key);
    }
    for (const auto& key : due) {
        int nstr = 0;
        double mx = 0.0;
        bool any = false;
        int total = 0;
        auto vi = votes.find(key);
        if (vi != votes.end()) {
            total = static_cast<int>(vi->second.size());
            for (const auto& v : vi->second) {
                if (v.first == STRANGER) nstr++;
                mx = any ? std::max(mx, v.second) : v.second;
                any = true;
            }
        }
        double last = last_t[key];
        decided[key] = json{{"status", "stranger"}, {"name", "Người lạ"}, {"votes", nstr}, {"total_votes", total},
                            {"similarity", py_round(mx, 4)}, {"faces", tries[key]}, {"exit", true}};
        labels[key] = "Người lạ";
        auto e = on_decision(key, static_cast<long long>(std::llround(last * 1000.0)), now);
        events.insert(events.end(), e.begin(), e.end());
    }
    return events;
}

// Counter(...).most_common(1): highest count, the first seen on ties
static std::pair<std::string, int> most_common(const std::vector<std::string>& ids) {
    std::vector<std::pair<std::string, int>> counts;
    for (const auto& i : ids) {
        auto it = std::find_if(counts.begin(), counts.end(), [&](const auto& p) { return p.first == i; });
        if (it == counts.end())
            counts.emplace_back(i, 1);
        else
            it->second++;
    }
    std::pair<std::string, int> best{"", 0};
    for (const auto& p : counts)
        if (p.second > best.second) best = p;
    return best;
}

std::optional<std::string> FaceVoting::fast_known(const TrackKey& key) const {
    static const std::vector<std::pair<std::string, double>> no_votes;
    static const std::vector<double> no_q;
    auto vi = votes.find(key);
    auto qi = qual.find(key);
    const auto& vs = vi == votes.end() ? no_votes : vi->second;
    const auto& qs = qi == qual.end() ? no_q : qi->second;
    std::vector<std::string> known_ids;
    size_t n = std::min(vs.size(), qs.size());
    double fq = key.cls == "head" ? head_fast_quality : fast_quality;
    for (size_t i = 0; i < n; ++i) {
        if (vs[i].first == STRANGER) continue;
        if (qs[i] >= fq && vs[i].second >= similarity + margin_for(key)) return vs[i].first;
    }
    for (size_t i = 0; i < n; ++i)
        if (vs[i].first != STRANGER) known_ids.push_back(vs[i].first);
    if (!known_ids.empty()) {
        auto [i, c] = most_common(known_ids);
        if (c >= 2 && static_cast<size_t>(c) * 2 > vs.size()) return i;
    }
    return std::nullopt;
}

void FaceVoting::decide(const TrackKey& key) {
    const auto& vs = votes[key];
    auto di = decided.find(key);
    if (di == decided.end() || jstr(di->second, "status") != "known") {
        auto fast = fast_known(key);
        if (fast) {
            const auto& [emp, sim] = best[key][*fast];
            int n = static_cast<int>(std::count_if(vs.begin(), vs.end(), [&](const auto& v) { return v.first == *fast; }));
            set_known(key, emp, sim, n, static_cast<int>(vs.size()));
            return;
        }
    }
    bool head = key.cls == "head";
    if (static_cast<int>(vs.size()) < (head ? std::min(min_votes, head_stranger_votes) : min_votes)) return;
    std::vector<std::string> ids;
    for (const auto& v : vs) ids.push_back(v.first);
    auto [ident, n] = most_common(ids);
    int total = static_cast<int>(vs.size());
    if (ident != STRANGER && n * 2 > total) {
        const auto& [emp, sim] = best[key][ident];
        set_known(key, emp, sim, n, total);
        return;
    }
    di = decided.find(key);
    // a recognised person stays recognised: later blurred / far faces never turn them into a stranger
    if (di != decided.end() && jstr(di->second, "status") == "known") return;
    std::map<std::string, int> counts;
    for (const auto& i : ids) counts[i]++;
    int max_known = 0;
    bool any_known = false;
    for (const auto& [i, c] : counts)
        if (i != STRANGER) {
            any_known = true;
            max_known = std::max(max_known, c);
        }
    if (any_known && max_known * 2 >= total) return;  // undecided: wait for more votes
    std::vector<double> vt0{0.0};
    auto ti = vote_t.find(key);
    const auto& vt = (ti == vote_t.end() || ti->second.empty()) ? vt0 : ti->second;
    int need = head ? head_stranger_votes : min_stranger_votes;
    if (total < need || (!head && vt.back() - vt.front() < min_stranger_span_s)) return;  // more / longer evidence
    double mx = -1e300;
    for (const auto& v : vs) mx = std::max(mx, v.second);
    json d = {{"status", "stranger"},
              {"name", "Người lạ"},
              {"votes", counts.count(STRANGER) ? counts[STRANGER] : 0},
              {"total_votes", total},
              {"similarity", py_round(mx, 4)}};
    decided[key] = d;
    labels[key] = "Người lạ";
}

void FaceVoting::set_known(const TrackKey& key, const json& emp, double sim, int n, int total) {
    json nm = get_or_null(emp, "name");
    json d = {{"status", "known"},
              {"name", py_truthy(nm) ? py_str(nm) : ""},
              {"employee_id", get_or_null(emp, "id")},
              {"employee_code", get_or_null(emp, "code")},
              {"department", get_or_null(emp, "department")},
              {"category", category_of(emp)},
              {"similarity", py_round(sim, 4)},
              {"votes", n},
              {"total_votes", total}};
    auto it = decided.find(key);
    json prev_id = it == decided.end() ? json() : get_or_null(it->second, "employee_id");
    if (prev_id != d["employee_id"])
        LOGI(LOGN, "rule %s: track %d recognised as %s (sim %.2f, %d/%d votes)", py_str(id).c_str(), key.track,
             d["name"].get<std::string>().c_str(), sim, n, total);
    std::string label = d["name"].get<std::string>();
    decided[key] = std::move(d);
    labels[key] = label.empty() ? "?" : label;
}

void FaceVoting::drop_named(const std::string& state, const TrackKey* k) {
    auto drop = [&](auto& m) {
        if (k)
            m.erase(*k);
        else
            m.clear();
    };
    if (state == "votes") drop(votes);
    else if (state == "best") drop(best);
    else if (state == "decided") drop(decided);
    else if (state == "qual") drop(qual);
    else if (state == "fired_as") drop(fired_as);
    else if (state == "vote_t") drop(vote_t);
    else if (state == "tries") drop(tries);
    else if (state == "last_t") drop(last_t);
    else if (state == "zone_t") drop(zone_t);
    else if (state == "shots") drop(shots);
}

void FaceVoting::drop_track_state(const TrackKey& key) {
    for (const auto& n : per_track_state()) drop_named(n, &key);
}

void FaceVoting::clear_track_state() {
    for (const auto& n : per_track_state()) drop_named(n, nullptr);
}

// (title, severity) of a recognised person by watchlist category
static std::pair<std::string, std::string> known_title(const json& d) {
    std::string cat = jstr(d, "category"), name = jstr(d, "name");
    if (cat == "blacklist") return {"Danh sách đen: " + name, "critical"};
    if (cat == "vip") return {"Khách VIP: " + name, "info"};
    return {"Nhân viên: " + name, ""};
}

static std::optional<std::string> label_of(const std::map<TrackKey, std::string>& labels, const TrackKey& k) {
    auto it = labels.find(k);
    if (it == labels.end()) return std::nullopt;
    return it->second;
}

// ---------------------------------------------------------------------------------------------- FaceRecognition
FaceRecognition::FaceRecognition(const json& rule, std::shared_ptr<RuleContext> c)
    : FaceVoting(rule, std::move(c), *rule_type("face_recognition")) {
    json a = get_or_null(cfg, "alert_on");
    alert_on = py_truthy(a) ? py_str(a) : "stranger";
}

bool FaceRecognition::alerting(const json& d) const {
    if (is_blacklist(&d) || alert_on == "all") return true;
    if (alert_on == "vip" || alert_on == "blacklist") return jstr(d, "status") == "known" && jstr(d, "category") == alert_on;
    return jstr(d, "status") == alert_on;
}

std::vector<Event> FaceRecognition::on_decision(const TrackKey& key, long long ts_ms, double now) {
    return maybe_fire(key, ts_ms, now);
}

std::vector<Event> FaceRecognition::maybe_fire(const TrackKey& key, long long ts_ms, double now) {
    auto di = decided.find(key);
    if (di == decided.end()) return {};
    const json d = di->second;
    auto bi = boxes.find(key);
    bool al = alerting(d);
    if (al)
        violating.insert(key);
    else
        violating.erase(key);
    // a held (coasting) box is the track's last known position: the face that decided came from a window of up to
    // 1 s before, the person may be gone by now - the event still fires (its image is realigned to the snap)
    if (bi == boxes.end() || !al || !zone_ok(key, bi->second, now)) return {};
    const Obj o = bi->second;
    std::string tag = ident_tag(d);
    // one event per track: a track reported as a stranger that is recognised later is not reported again as that
    // employee / VIP (2026-11-20; the track's identity still updates for the LiveView); a blacklisted person always
    // is (may_fire_as: blacklist tags pass)
    if (!may_fire_as(key, tag)) return {};
    fired(key, tag);
    std::string ttl, sev;
    if (jstr(d, "status") == "known")
        std::tie(ttl, sev) = known_title(d);
    else
        ttl = "Phát hiện người lạ";
    Event ev = make_event(ts_ms, &o, d, ttl, label_of(labels, key));
    if (!sev.empty()) {
        json cs = get_or_null(cfg, "severity");
        ev.severity = sev == "critical" ? sev : (py_truthy(cs) ? py_str(cs) : sev);
    }
    if (sev == "critical") urgent(ev);
    ev.crop = true;
    attach_shot(ev, key, &d);
    return {ev};
}

std::vector<Event> FaceRecognition::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    for (const Obj& o : objs)
        if (decided.count(o.key())) {
            auto e = maybe_fire(o.key(), ts_ms, now);
            events.insert(events.end(), e.begin(), e.end());
        }
    return events;
}

// ---------------------------------------------------------------------------------------------- FaceAttendance
FaceAttendance::FaceAttendance(const json& rule, std::shared_ptr<RuleContext> c)
    : FaceVoting(rule, std::move(c), *rule_type("face_attendance")), attendance(std::make_shared<AttendanceStore>()) {
    json m = get_or_null(cfg, "mode");
    std::string md = py_truthy(m) ? py_str(m) : "both";
    mode = std::find(ATTENDANCE_MODES.begin(), ATTENDANCE_MODES.end(), md) != ATTENDANCE_MODES.end() ? md : "both";
    const json* ce = get(cfg, "checkin_event");
    checkin_event = ce ? py_truthy(*ce) : true;
    const json* se = get(cfg, "sighting_event");
    sighting_event = se ? py_truthy(*se) : true;
    sighting_cooldown_s = std::max(0.0, cfg_float("sighting_cooldown_min", 10.0)) * 60.0;
}

void FaceAttendance::drop_named(const std::string& state, const TrackKey* k) {
    if (state == "recorded") {
        if (k)
            recorded.erase(*k);
        else
            recorded.clear();
        return;
    }
    FaceVoting::drop_named(state, k);
}

std::vector<Event> FaceAttendance::on_decision(const TrackKey& key, long long ts_ms, double now) {
    auto bi = boxes.find(key);
    if (bi == boxes.end()) return {};
    const Obj o = bi->second;
    return handle(key, o, ts_ms, now);
}

std::vector<Event> FaceAttendance::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    for (const Obj& o : objs)
        if (decided.count(o.key())) {
            auto e = handle(o.key(), o, ts_ms, now);
            events.insert(events.end(), e.begin(), e.end());
        }
    return events;
}

std::vector<Event> FaceAttendance::handle(const TrackKey& key, const Obj& o, long long ts_ms, double now) {
    auto di = decided.find(key);
    if (di == decided.end() || !zone_ok(key, o, now)) return {};  // held: the last known box (see FaceRecognition::maybe_fire)
    const json d = di->second;
    if (is_blacklist(&d)) {
        violating.insert(key);
        std::string tag = ident_tag(d);
        if (!may_fire_as(key, tag)) return {};
        fired(key, tag);
        auto [ttl, sev] = known_title(d);
        json extra = d;
        extra["kind"] = "blacklist";
        Event ev = make_event(ts_ms, &o, extra, ttl, label_of(labels, key));
        ev.severity = sev;
        ev.crop = true;
        attach_shot(ev, key, &d);
        return {urgent(ev)};
    }
    if (jstr(d, "status") != "known" || jstr(d, "category") != "staff") return {};
    json emp_id = get_or_null(d, "employee_id");
    auto ri = recorded.find(key);
    if (ri != recorded.end()) {
        if (now - ri->second >= touch_every_s) {
            ri->second = now;
            attendance->touch(emp_id, camera_id, ts_ms, mode);
        }
        return {};
    }
    recorded[key] = now;
    bool first = attendance->sight(emp_id, camera_id, ts_ms, mode, id);
    std::string nm = jstr(d, "name");
    if (first && checkin_event) {
        json extra = d;
        extra["kind"] = "check_in";
        extra["mode"] = mode;
        Event ev = make_event(ts_ms, &o, extra, "Điểm danh vào: " + nm, label_of(labels, key));
        ev.crop = true;
        attach_shot(ev, key, &d);
        attendance->set_first_event(emp_id, ts_ms, source_event_id(ev));
        sighted[emp_id] = now;
        return {ev};
    }
    auto si = sighted.find(emp_id);
    double last = si == sighted.end() ? -1e18 : si->second;
    if (!sighting_event || now - last < sighting_cooldown_s) return {};
    sighted[emp_id] = now;
    json extra = d;
    extra["kind"] = "sighting";
    extra["mode"] = mode;
    Event ev = make_event(ts_ms, &o, extra, "Nhận diện: " + nm, label_of(labels, key));
    ev.crop = true;
    attach_shot(ev, key, &d);
    return {ev};
}

// ---------------------------------------------------------------------------------------------- UnauthorizedPerson
UnauthorizedPerson::UnauthorizedPerson(const json& rule, std::shared_ptr<RuleContext> c)
    : FaceVoting(rule, std::move(c), *rule_type("unauthorized_person")) {
    json ids = get_or_null(cfg, "allowed_employees");
    if (py_truthy(ids) && ids.is_array())
        for (const json& v : ids)
            if (!v.is_null()) allowed_ids.insert(py_str(v));
    json deps = get_or_null(cfg, "allowed_departments");
    if (py_truthy(deps) && deps.is_array())
        for (const json& v : deps) {
            if (!py_truthy(v)) continue;
            std::string s = strip(py_str(v));
            if (!s.empty()) allowed_departments.insert(casefold(s));
        }
    const json* av = get(cfg, "allow_vip");
    allow_vip = av ? py_truthy(*av) : true;
    const json* au = get(cfg, "alert_unknown");
    alert_unknown = au ? py_truthy(*au) : true;
    unknown_timeout_s = std::max(1.0, cfg_float("unknown_timeout_s", 10.0));
}

void UnauthorizedPerson::drop_named(const std::string& state, const TrackKey* k) {
    if (state == "enter") {
        if (k)
            enter.erase(*k);
        else
            enter.clear();
        return;
    }
    FaceVoting::drop_named(state, k);
}

bool UnauthorizedPerson::allowed(const json& d) const {
    if (jstr(d, "status") != "known" || jstr(d, "category") == "blacklist") return false;
    std::string eid = jstr(d, "employee_id");
    if (jstr(d, "category") == "vip") return allow_vip || allowed_ids.count(eid);
    if (allowed_ids.empty() && allowed_departments.empty()) return true;
    if (allowed_ids.count(eid)) return true;
    json dep = get_or_null(d, "department");
    std::string dept = casefold(strip(py_truthy(dep) ? py_str(dep) : ""));
    return !dept.empty() && allowed_departments.count(dept);
}

std::optional<std::string> UnauthorizedPerson::reason(const json* d) const {
    if (!d) return std::nullopt;
    if (is_blacklist(d)) return std::string("blacklist");
    if (jstr(*d, "status") == "stranger") return std::string("stranger");
    if (allowed(*d)) return std::nullopt;
    return std::string("not_allowed");
}

std::vector<Event> UnauthorizedPerson::on_decision(const TrackKey& key, long long ts_ms, double now) {
    auto bi = boxes.find(key);
    if (bi == boxes.end()) return {};
    const Obj o = bi->second;
    return check(key, o, ts_ms, now);
}

std::vector<Event> UnauthorizedPerson::on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) {
    std::vector<Event> events;
    std::set<TrackKey> present;
    for (const Obj& o : objs) {
        TrackKey k = o.key();
        present.insert(k);
        if (o.held) continue;
        if (in_zone(o)) {
            enter.emplace(k, now);
        } else {
            enter.erase(k);
            violating.erase(k);
            continue;
        }
        auto e = check(k, o, ts_ms, now);
        events.insert(events.end(), e.begin(), e.end());
    }
    for (auto it = violating.begin(); it != violating.end();) {
        if (!present.count(*it))
            it = violating.erase(it);
        else
            ++it;
    }
    return events;
}

std::vector<Event> UnauthorizedPerson::check(const TrackKey& key, const Obj& o, long long ts_ms, double now) {
    // on_frame skips held boxes; a decision (on_decision) may come while the box is held: last known box
    auto ei = enter.find(key);
    if (ei == enter.end()) return {};
    auto di = decided.find(key);
    const json* d = di == decided.end() ? nullptr : &di->second;
    auto rs = reason(d);
    if (!rs && !d && alert_unknown && now - ei->second >= unknown_timeout_s) rs = "unknown";
    if (!rs) {
        if (d) violating.erase(key);
        return {};
    }
    violating.insert(key);
    std::string tag = *rs == "blacklist" ? ident_tag(*d) : *rs;
    // "unknown" (no decision within unknown_timeout_s) is followed by one event once the faces decide
    if (!may_fire_as(key, tag, {"unknown"})) return {};
    fired(key, tag);
    double dwell = py_round(now - ei->second, 1);
    json extra;
    std::string ttl;
    if (*rs == "unknown") {
        extra = {{"status", "unknown"}, {"name", "Không rõ danh tính"}, {"reason", *rs}, {"dwell_s", dwell}};
        ttl = "Người không xác định trong vùng";
    } else {
        extra = d ? *d : json::object();
        extra["reason"] = *rs;
        extra["dwell_s"] = dwell;
        std::string nm = jstr(extra, "name");
        if (*rs == "blacklist")
            ttl = "Danh sách đen trong vùng: " + nm;
        else if (*rs == "stranger")
            ttl = "Người lạ vào vùng cấm";
        else
            ttl = "Không được phép vào vùng: " + nm;
    }
    auto lab = label_of(labels, key);
    if (!lab || lab->empty()) lab = jstr(extra, "name");
    Event ev = make_event(ts_ms, &o, extra, ttl, lab);
    if (*rs == "blacklist") {
        ev.severity = "critical";
        urgent(ev);
    }
    ev.crop = true;
    attach_shot(ev, key, d);
    return {ev};
}

}  // namespace aibox
