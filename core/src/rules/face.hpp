// Face rules (port of the face half of runner/aibox_runner/rules/recognition.py): per-track identity votes over the
// engine's face_emb attributes (FaceVoting), face_recognition, face_attendance, unauthorized_person.
#pragma once

#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../attendance.hpp"
#include "base.hpp"

namespace aibox {

extern const std::vector<std::string> CATEGORIES;  // staff, vip, blacklist

// Best matching employee for an embedding (cosine similarity on unit vectors): (employee index or -1, similarity).
std::pair<long, double> cosine_best(const std::vector<float>& vec, RuleContext& ctx);
std::string category_of(const json& emp);

class FaceVoting : public Rule {
public:
    static const char* STRANGER;
    FaceVoting(const json& rule, std::shared_ptr<RuleContext> ctx, const RuleTypeInfo& info);

    double similarity, min_quality, fast_quality, fast_margin, min_stranger_span_s;
    int min_votes, min_stranger_votes;
    // head boxes (v0.10.2): one vote = the best face of a 1 s window -> a clear vote decides at any quality,
    // a stranger needs head_stranger_votes votes and no time span
    double head_fast_quality;
    int head_stranger_votes;
    // head boxes, like the pi5 face pipeline (one best good face per 1 s window, a single match decides): one vote at
    // >= similarity + head_fast_margin decides at any quality (v0.10.2: margin 0.1)
    double head_fast_margin;
    // a head track with faces embedded but no decision (all too blurred / small to vote) is a stranger once it is
    // gone (no live box, no face) for stranger_exit_s; 0 = off (default)
    double stranger_exit_s;
    std::map<TrackKey, int> tries;       // faces embedded (voting or not)
    std::map<TrackKey, double> last_t;   // last live (not held) box or face of the track (s)
    std::map<TrackKey, double> zone_t;   // last live box inside the polygon (s); rules with a polygon only
    // a decision counts inside the zone when the track's current (last known, maybe held) box is inside, or when it
    // was inside at the time of the face that decided (face_t, -0.5 s tolerance: crops follow crop_only one frame
    // late): the best face of a 1 s window may come from just before the person stepped out
    bool zone_ok(const TrackKey& key, const Obj& o, double face_t) const;

    std::map<TrackKey, std::vector<double>> vote_t;
    std::map<TrackKey, std::vector<double>> qual;
    std::map<TrackKey, std::vector<std::pair<std::string, double>>> votes;
    // track -> employee id -> (employee {id, name, code, department, category}, best similarity)
    std::map<TrackKey, std::map<std::string, std::pair<json, double>>> best;
    // decided[key] = {status: known|stranger, name, employee_id, employee_code, department, category, similarity,
    // votes, total_votes} (the same dict as the Python runner; it becomes the event's extra)
    std::map<TrackKey, json> decided;
    std::map<TrackKey, std::set<std::string>> fired_as;
    // the engine's head crop (Attr.jpg) of each identity's best (highest similarity) vote, per track: the event image
    // of the face that decided (see Event::face_jpg). Ident = employee id or STRANGER.
    struct FaceShot {
        std::string jpg;
        long long ts = 0;  // frame time of that face (epoch ms)
        double sim = -1;
    };
    std::map<TrackKey, std::map<std::string, FaceShot>> shots;
    // ev.face_jpg / face_ts: the crop of the decision's identity (d), else the track's newest crop; none = no crop
    void attach_shot(Event& ev, const TrackKey& key, const json* d) const;
    size_t state_size() const override {
        size_t n = Rule::state_size() + tries.size() + last_t.size() + zone_t.size() + vote_t.size() + qual.size() +
                   votes.size() + best.size() + decided.size() + fired_as.size() + shots.size();
        return n;
    }

    std::vector<Event> on_attr(const Attr& a, long long ts_ms, double now) override;
    std::vector<Obj> candidates(double now, const std::vector<Obj>& objs) override;

    double margin_for(const TrackKey& key) const { return key.cls == "head" ? head_fast_margin : fast_margin; }
    bool may_fire_as(const TrackKey& key, const std::string& tag, const std::vector<std::string>& upgrade_from = {}) const;
    void fired(const TrackKey& key, const std::string& tag) { fired_as[key].insert(tag); }
    std::string ident_tag(const json& d) const;
    static bool is_blacklist(const json* d);

protected:
    virtual std::vector<Event> on_decision(const TrackKey&, long long, double) { return {}; }
    // Python per_track_state() names: FaceVoting.FACE_STATE
    virtual std::vector<std::string> per_track_state() const {
        return {"votes", "best", "decided", "qual", "fired_as", "vote_t", "tries", "last_t", "zone_t", "shots"};
    }
    std::vector<Event> gc(double now, long long ts_ms) override;
    virtual void drop_named(const std::string& name, const TrackKey* key);  // key nullptr = clear all
    void drop_track_state(const TrackKey& key) override;
    void clear_track_state() override;

private:
    std::vector<Event> exit_strangers(double now);
    std::optional<std::string> fast_known(const TrackKey& key) const;
    void decide(const TrackKey& key);
    void set_known(const TrackKey& key, const json& emp, double sim, int n, int total);
};

class FaceRecognition : public FaceVoting {
public:
    FaceRecognition(const json& rule, std::shared_ptr<RuleContext> ctx);
    std::string alert_on;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;

protected:
    std::vector<Event> on_decision(const TrackKey& key, long long ts_ms, double now) override;

private:
    bool alerting(const json& d) const;
    std::vector<Event> maybe_fire(const TrackKey& key, long long ts_ms, double now);
};

class FaceAttendance : public FaceVoting {
public:
    FaceAttendance(const json& rule, std::shared_ptr<RuleContext> ctx);
    static constexpr double touch_every_s = 5.0;
    std::string mode;
    bool checkin_event, sighting_event;
    double sighting_cooldown_s;
    std::map<json, double> sighted;          // employee id -> last attendance event time on this camera (s)
    std::map<TrackKey, double> recorded;     // track -> last check-out update
    std::shared_ptr<AttendanceStore> attendance;  // the core replaces this private store with its shared one
    size_t state_size() const override { return FaceVoting::state_size() + sighted.size() + recorded.size(); }
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;

protected:
    std::vector<Event> on_decision(const TrackKey& key, long long ts_ms, double now) override;
    std::vector<std::string> per_track_state() const override {
        auto s = FaceVoting::per_track_state();
        s.push_back("recorded");
        return s;
    }
    void drop_named(const std::string& name, const TrackKey* key) override;

private:
    std::vector<Event> handle(const TrackKey& key, const Obj& o, long long ts_ms, double now);
};

class UnauthorizedPerson : public FaceVoting {
public:
    UnauthorizedPerson(const json& rule, std::shared_ptr<RuleContext> ctx);
    std::set<std::string> allowed_ids, allowed_departments;
    bool allow_vip, alert_unknown;
    double unknown_timeout_s;
    std::map<TrackKey, double> enter;
    size_t state_size() const override { return FaceVoting::state_size() + enter.size(); }
    bool allowed(const json& d) const;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;

protected:
    std::vector<Event> on_decision(const TrackKey& key, long long ts_ms, double now) override;
    std::vector<std::string> per_track_state() const override {
        auto s = FaceVoting::per_track_state();
        s.push_back("enter");
        return s;
    }
    void drop_named(const std::string& name, const TrackKey* key) override;

private:
    std::optional<std::string> reason(const json* d) const;
    std::vector<Event> check(const TrackKey& key, const Obj& o, long long ts_ms, double now);
};

}  // namespace aibox
