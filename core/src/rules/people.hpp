// People functions (port of runner/aibox_runner/rules/people.py): queue (hàng chờ), person_down (người ngã / nằm),
// tailgating (đi theo đuôi qua cửa).
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "counting.hpp"
#include "face.hpp"

namespace aibox {

class QueueMonitor : public Rule {
public:
    static constexpr double exit_grace_s = 3.0, min_wait_s = 5.0, under_grace_s = 2.5;
    QueueMonitor(const json& rule, std::shared_ptr<RuleContext> ctx);
    int max_people;
    double max_wait_s, sustain_s;
    OrderedDict<TrackKey, double> enter, out_since, first;
    OrderedDict<TrackKey, bool> wait_fired;  // "waits too long" reported for the current wait
    std::vector<double> waits;  // finished waits, newest last (last 50)
    std::optional<double> over_since, under_since;
    int count = 0;
    double longest = 0.0;  // longest wait of the people in the queue now, s
    size_t state_size() const override {
        return Rule::state_size() + enter.size() + out_since.size() + first.size() + waits.size() + wait_fired.size();
    }
    json counter() const override;
    std::optional<double> avg_wait() const;
    bool can_fire_track(const TrackKey& key, double now) const;
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    std::vector<Event> on_track_gone(const TrackKey& key, long long ts_ms) override;

protected:
    void drop_track_state(const TrackKey& k) override;
    void clear_track_state() override;

private:
    void finish(const TrackKey& k, double end);
};

class PersonDown : public Rule {
public:
    static constexpr double stand_ratio = 1.4;
    PersonDown(const json& rule, std::shared_ptr<RuleContext> ctx);
    double lying_ratio, min_down_s, max_move, fall_window_s;
    bool require_fall;
    double frame_aspect = 16.0 / 9.0;  // width / height of the frame; set by CameraRules from the boxes message
    OrderedDict<TrackKey, double> stood;
    OrderedDict<TrackKey, std::pair<double, Point>> down;
    OrderedDict<TrackKey, bool> fired_down;  // reported while down; cleared when the person stands up again
    double ratio(const Obj& o) const;  // pixel width / height of the box
    size_t state_size() const override { return Rule::state_size() + stood.size() + down.size() + fired_down.size(); }
    void set_frame_aspect(double a) override { frame_aspect = a; }
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;

protected:
    void drop_track_state(const TrackKey& k) override {
        stood.erase(k);
        down.erase(k);
        fired_down.erase(k);
    }
    void clear_track_state() override {
        stood.clear();
        down.clear();
        fired_down.clear();
    }
};

class Tailgating : public FaceVoting {
public:
    static constexpr double flash_s = 3.0;
    Tailgating(const json& rule, std::shared_ptr<RuleContext> ctx);
    std::string direction;
    double window_s, decide_wait_s;
    LineCrosser crosser;
    struct Member {
        TrackKey key;
        long long ts;
        Obj obj;
    };
    struct Group {
        double start;
        std::vector<Member> members;
    };
    std::vector<Group> groups;
    OrderedDict<TrackKey, double> flash;
    std::map<TrackKey, json> ids;  // identity of crossed tracks, kept after the track is gone
    size_t state_size() const override {
        size_t n = FaceVoting::state_size() + flash.size() + ids.size() + crosser.armed.size() + crosser.pending.size() +
                   crosser.crossed_at.size();
        for (const auto& g : groups) n += 1 + g.members.size();
        return n;
    }
    bool active(long long ts_ms) const override;
    void reset() override;
    std::vector<Event> on_frame(long long ts_ms, double now, const std::vector<Obj>& objs) override;
    json shapes() const override;
    json box_facts(const TrackKey& k, long long) const override { return crosser.facts(k); }

protected:
    std::vector<Event> gc(double now, long long ts_ms) override;
    std::vector<std::string> per_track_state() const override {
        auto s = FaceVoting::per_track_state();
        s.push_back("flash");
        return s;
    }
    void drop_named(const std::string& name, const TrackKey* key) override;

private:
    const json* identity(const TrackKey& k) const;
    bool suspect(const TrackKey& k) const;
    bool in_groups(const TrackKey& k) const;
    std::vector<Event> judge(const Group& g, long long ts_ms, double now);
};

}  // namespace aibox
