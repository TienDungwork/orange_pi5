// Core orchestration (port of runner/aibox_runner/runner.py): API config -> engine desired state + rule sets;
// engine messages -> rules -> events / LiveView; skip_crop / crop_only / shots back to the engine; status, face
// enrollment and attendance loops.
#pragma once

#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "api.hpp"
#include "attendance.hpp"
#include "capabilities.hpp"
#include "control_plane.hpp"
#include "counters.hpp"
#include "engine.hpp"
#include "events.hpp"
#include "faces.hpp"
#include "liveview.hpp"
#include "npu_history.hpp"
#include "rules/camera_rules.hpp"
#include "settings.hpp"
#include "trackshots.hpp"

namespace aibox {

extern const char* CORE_VERSION;
constexpr double AUTO_FPS_MAX = 25.0;
constexpr double PROBE_TTL_S = 3600.0;
constexpr double SHOT_MAX_AGE_S = 120.0;

double parse_rate(const json& v);  // ffprobe r_frame_rate "25/1" -> 25.0 (0 = unknown)
constexpr double SHOT_HARD_MAX_AGE_S = 900.0;
// shot-*.jpg files older than max_age_s are deleted, except the ones `pending` says an event will still collect
// (a queued event, a track whose event is not sent yet), up to SHOT_HARD_MAX_AGE_S
int sweep_shots(const std::string& snap_dir, double max_age_s = SHOT_MAX_AGE_S,
                const std::function<bool(const std::string& req)>& pending = nullptr);
std::optional<double> plate_interval(const std::vector<json>& raw_rules);

class Core {
public:
    // api / engine / mqtt / plane: injected (tests, replay) or created from the settings (nullptr)
    Core(Settings settings, IApi* api = nullptr, IEngine* engine = nullptr, IMqttBus* mqtt = nullptr, bool probe = true,
         ControlPlane* plane = nullptr);
    ~Core();

    Settings s;
    Signal stop_event;
    Signal config_changed;
    std::string state_dir;
    IApi* api;
    IEngine* engine;
    IMqttBus* mqtt;
    ControlPlane* plane;  // config in; events, LiveView boxes and status out
    LiveView liveview;
    std::unique_ptr<EventPipeline> events;
    std::shared_ptr<AttendanceStore> attendance;
    std::shared_ptr<CounterStore> counters;  // shared by every rule (per-minute report buckets, spooled)
    std::unique_ptr<FaceEnroller> faces;
    std::unique_ptr<TrackShots> track_shots;  // Nx best shots of tracks without an event (nx_best_shot cameras)

    // replay / tests: the clock of the skip_crop / crop_only resend timer (monotonic seconds) and the event sink
    std::function<double()> clock = mono_s;
    std::function<void(const Event&)> event_sink;  // default: events->submit
    double skip_resend_s = 5.0;

    bool refresh_config();
    void apply_config(const json& cfg);
    void on_message(const Message& msg);
    json status();
    json status_locked();  // the parts of status() under mu_ (no file system access)
    json camera_info(const std::string& cid);
    std::optional<BBox> box_at(const std::string& cam, const std::vector<TrackKey>& keys, long long ts);
    void sync_skip_crop(const std::string& cam, const CameraRules& rs);
    void sync_crop_only(const std::string& cam, CameraRules* rs, const std::vector<Obj>& objs);
    void sync_shots(const std::string& cam, CameraRules& rs, const Attr* attr = nullptr);

    void run();       // blocks until stop_event
    void shutdown();  // stop threads, final attendance + counter flush

    // state (guarded by mu())
    std::recursive_mutex& mu() { return mu_; }
    json config = json::object();
    std::map<std::string, json> cameras;
    std::map<std::string, std::shared_ptr<CameraRules>> rule_sets;
    std::map<std::string, CameraPlan> plans;
    std::map<std::string, std::pair<std::string, std::shared_ptr<Rule>>> rule_objs;
    std::map<std::string, std::vector<json>> raw_rules_by_cam;  // for status (rules not ported yet)
    std::map<std::string, json> cam_state;
    std::set<std::string> run_cams;              // cameras the current config runs on the engine
    std::set<std::string> best_shot_cams;        // of those: nx_best_shot (an Nx camera, the box in Nx mode)
    std::map<std::string, double> down_since;    // camera -> clock() when it went down after being up
    // a camera that was up and is down for less than this is still reported up (a looping test stream / an RTSP
    // server restart reconnects within ~10 s); the log still says down at once
    static constexpr double CAM_DOWN_GRACE_S = 20.0;
    std::map<std::string, json> stream_info;
    json last_stat = json::object();
    NpuHistory npu_hist;          // measured NPU ms/s per camera and plan (npu_history.hpp), state dir npu_history.json
    double npu_hist_saved = 0;    // clock() of the last save
    std::optional<double> config_ok_at;

private:
    void emit(const Event& ev);
    std::optional<std::vector<json>> probe(const std::string& url);
    void correct_src_fps(const json& per_cam);  // probed source rate too low vs the decoded rate: fix + re-plan
    json load_json(const std::string& name, const json& def);
    void save_json(const std::string& name, const json& value);
    void config_loop();
    void status_loop();
    void register_osd_streams();  // live output "stream": go2rtc accepts the engine's RTSP push osd/<camera>
    static std::string plan_sig(const CameraPlan& p);  // NpuHistory: what a measurement belongs to
    void faces_loop();
    void faces_round();
    void attendance_loop();
    void counters_loop();

    std::recursive_mutex mu_;
    std::unique_ptr<IApi> own_api_;
    std::unique_ptr<EngineManager> own_engine_;
    std::unique_ptr<IMqttBus> own_mqtt_;
    std::unique_ptr<ControlPlane> own_plane_;
    bool probe_enabled_;
    std::mutex probe_mu_;
    json probe_cache_;
    std::map<std::string, std::string> failed_seen_;
    std::atomic<bool> replan_{false};
    std::map<std::string, int> src_fps_high_;  // camera -> stats in a row decoding clearly above its probed rate
    static constexpr int SRC_FPS_FIX_STATS = 3;
    std::map<std::pair<std::string, std::string>, std::pair<std::vector<int>, double>> skip_sent_;
    std::map<std::string, std::map<std::string, std::pair<std::optional<std::vector<int>>, double>>> only_sent_;
    long long shot_n_ = 0;
    std::vector<std::thread> threads_;
};

}  // namespace aibox
