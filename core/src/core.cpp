#include "core.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <memory>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "mqtt.hpp"
#include "process.hpp"

namespace aibox {

static const char* LOGN = "aibox.runner";
const char* CORE_VERSION = "0.1.0-core";

double parse_rate(const json& v) {
    std::string s = py_truthy(v) ? py_str(v) : "";
    size_t slash = s.find('/');
    std::string num = s.substr(0, slash), den = slash == std::string::npos ? "" : s.substr(slash + 1);
    auto n = py_float(json(num));
    auto d = den.empty() ? std::optional<double>(1.0) : py_float(json(den));
    if (!n || !d || *d == 0) return 0.0;
    double fps = *n / *d;
    return (fps > 0 && fps < 240) ? py_round(fps, 3) : 0.0;
}

int sweep_shots(const std::string& snap_dir, double max_age_s, const std::function<bool(const std::string&)>& pending) {
    // best-moment snaps nobody collected (in flight when the core restarted, or a lost reply)
    int n = 0;
    std::unique_ptr<DIR, int (*)(DIR*)> dir_h(opendir(snap_dir.c_str()), &closedir);
    DIR* d = dir_h.get();
    if (!d) return 0;
    double now = wall_s();
    while (dirent* e = readdir(d)) {
        std::string name = e->d_name;
        if (!starts_with(name, "shot-") || !ends_with(name, ".jpg")) continue;
        std::string p = snap_dir + "/" + name;
        struct stat st {};
        if (stat(p.c_str(), &st) != 0) continue;
        const double age = now - static_cast<double>(st.st_mtime);
        if (!(age > max_age_s)) continue;
        // an event waiting in the encode queue / a vehicle still collecting its frames: keep it (bounded)
        if (pending && age <= SHOT_HARD_MAX_AGE_S && pending(name.substr(0, name.size() - 4))) continue;
        if (::unlink(p.c_str()) == 0) ++n;
    }
    return n;
}

std::optional<double> plate_interval(const std::vector<json>& raw_rules) {
    std::vector<double> vals;
    for (const json& r : raw_rules) {
        auto req = rule_requires(r);
        if (std::find(req.begin(), req.end(), "plate:read") == req.end()) continue;
        const RuleTypeInfo* info = rule_type(py_str(get_or_null(r, "type")));
        json cfgv = get_or_null(r, "config");
        std::optional<double> v = info ? plate_interval_for(*info, cfgv.is_object() ? cfgv : json::object()) : std::nullopt;
        if (!v || *v == 0) return std::nullopt;
        vals.push_back(*v);
    }
    if (vals.empty()) return std::nullopt;
    return *std::min_element(vals.begin(), vals.end());
}

// ------------------------------------------------------------------ Core
Core::Core(Settings settings, IApi* api_in, IEngine* engine_in, IMqttBus* mqtt_in, bool probe, ControlPlane* plane_in)
    : s(std::move(settings)), state_dir(s.spool_dir), api(api_in), engine(engine_in), mqtt(mqtt_in), plane(plane_in),
      liveview(s.min_display_conf), probe_enabled_(probe) {
    make_dirs(state_dir);
    if (!api) {
        own_api_ = std::make_unique<ApiClient>(s.api_url, s.worker_token, s.username, s.password, s.api_timeout);
        api = own_api_.get();
    }
    if (!engine) {
        own_engine_ = std::make_unique<EngineManager>(s.engine_cmd, [this](const Message& m) { on_message(m); }, stop_event);
        engine = own_engine_.get();
    }
    if (!mqtt) {
        if (mqtt_available() && s.mqtt_enabled)
            own_mqtt_ = std::make_unique<MosquittoBus>(s.mqtt_host, s.mqtt_port, s.mqtt_user, s.mqtt_pass, s.topic_prefix,
                                                       [this] { config_changed.set(); }, true);
        else
            own_mqtt_ = std::make_unique<NullMqttBus>(s.topic_prefix);
        mqtt = own_mqtt_.get();
    }
    if (!plane) {
        own_plane_ = std::make_unique<AiboxdPlane>(*api, *mqtt);
        plane = own_plane_.get();
    }
    // no-post (shadow): events are built into the own spool and stay pending (trimmed to max_pending), attendance
    // records stay dirty in the own state.json; nothing reaches the API
    EventPipeline::Send send_event;
    AttendanceStore::Send send_att;
    CounterStore::Send send_counters;
    if (!s.no_post) send_event = [this](const OutgoingEvent& ev) { plane->publish_event(ev); };
    if (!s.no_post && plane->box_features()) {
        send_att = [this](const json& items) { api->post_attendance(items); };
        send_counters = [this](const json& items) { api->post_counters(items); };
    }
    events = std::make_unique<EventPipeline>(
        state_dir + "/events", engine, [this](const std::string& cid) { return camera_info(cid); }, send_event,
        stop_event, s.snap_timeout_s, 10.0, 200, 2000, 85,
        [this](const std::string& cam, const std::vector<TrackKey>& keys, long long ts) { return box_at(cam, keys, ts); });
    attendance = std::make_shared<AttendanceStore>(state_dir + "/attendance", send_att);
    // per-minute report counters (line crossings, crowd / queue / parking samples, heatmap cells); also the
    // vehicle_access "inside" state next to them (same spool layout as the Python runner)
    counters = std::make_shared<CounterStore>(state_dir + "/counters", send_counters);
    if (s.no_post) LOGW(LOGN, "no-post (shadow) mode: nothing is posted to the API, no face enrollment");
    faces = std::make_unique<FaceEnroller>(*api, *engine, s.snap_dir);
    TrackShots::Send send_shot;
    if (!s.no_post && plane->box_features()) send_shot = [this](const json& item) { api->post_track_shot(item); };
    track_shots = std::make_unique<TrackShots>(
        engine, send_shot,
        [this](const std::string& cam, const std::vector<TrackKey>& keys, long long ts) { return box_at(cam, keys, ts); },
        [this] { return events->crop_params(); }, stop_event, s.snap_timeout_s);
    probe_cache_ = load_json("probe.json", json::object());
    if (!probe_cache_.is_object()) probe_cache_ = json::object();
    npu_hist = NpuHistory(s.npu_history_min);
    npu_hist.from_json(load_json("npu_history.json", json::object()));
}

std::string Core::plan_sig(const CameraPlan& p) {
    std::vector<std::string> ids = p.model_ids();
    std::sort(ids.begin(), ids.end());
    return dumps(json{{"models", ids}, {"model_fps", p.model_fps_json()}});
}

Core::~Core() {
    stop_event.set();
    config_changed.set();
    if (own_engine_) own_engine_->stop();  // no engine callbacks into a half-destroyed core
    if (own_mqtt_) own_mqtt_->close();     // nor MQTT callbacks (config_changed)
    for (auto& t : threads_)
        if (t.joinable()) t.join();
    if (track_shots) track_shots->join();
    if (events) events->join();
}

json Core::load_json(const std::string& name, const json& def) {
    std::string text;
    if (!read_file(state_dir + "/" + name, text)) return def;
    json j = json::parse(text, nullptr, false);
    return j.is_discarded() ? def : j;
}

void Core::save_json(const std::string& name, const json& value) {
    if (!write_file_atomic(state_dir, name, dumps(value))) LOGW(LOGN, "cannot save %s", name.c_str());
}

json Core::camera_info(const std::string& cid) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto it = cameras.find(cid);
    return it == cameras.end() ? json() : it->second;
}

// ------------------------------------------------------------------ config
bool Core::refresh_config() {
    json cfg;
    try {
        cfg = plane->get_config();
    } catch (const ApiError& exc) {
        LOGW(LOGN, "runtime config unavailable (%s)", exc.what());
        bool have;
        {
            std::lock_guard<std::recursive_mutex> lk(mu_);
            have = py_truthy(config);
        }
        if (!have) {
            json cached = load_json("config.json", json());
            if (py_truthy(cached)) {
                LOGW(LOGN, "using cached runtime config (version %s)", py_str(get_or_null(cached, "version")).c_str());
                apply_config(cached);
            }
        }
        return false;
    }
    config_ok_at = wall_s();
    save_json("config.json", cfg);
    apply_config(cfg);
    return true;
}

std::optional<std::vector<json>> Core::probe(const std::string& url) {
    // (width, height, codec, source fps; 0 = unknown); cached in probe.json for PROBE_TTL_S
    {
        std::lock_guard<std::mutex> lk(probe_mu_);
        json cached = get_or_null(probe_cache_, url.c_str());
        if (cached.is_array() && cached.size() >= 5) {
            auto t = py_float(cached[4]);
            if (t && wall_s() - *t < PROBE_TTL_S) return std::vector<json>(cached.begin(), cached.begin() + 4);
        }
    }
    std::string lower = url;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const char* path_env = std::getenv("PATH");
    if (!probe_enabled_ || !(starts_with(lower, "rtsp://") || starts_with(lower, "rtsps://")) ||
        find_exe("ffprobe", path_env ? path_env : "").empty())
        return std::nullopt;
    auto out = run_capture({"ffprobe", "-v", "error", "-rtsp_transport", "tcp", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,codec_name,r_frame_rate", "-of", "json", url},
                           10.0);
    std::vector<json> info;
    try {
        if (!out) throw std::runtime_error("ffprobe failed");
        json st = json::parse(*out).at("streams").at(0);
        json codec = get_or_null(st, "codec_name");
        // value(): a non-integer size from ffprobe throws bad_optional_access (caught below), never UB
        info = {py_int(st.at("width")).value(), py_int(st.at("height")).value(), py_truthy(codec) ? py_str(codec) : "",
                parse_rate(get_or_null(st, "r_frame_rate"))};
    } catch (const std::exception& exc) {
        LOGW(LOGN, "probe failed for %s: %s", url.c_str(), exc.what());
        return std::nullopt;
    }
    std::lock_guard<std::mutex> lk(probe_mu_);
    json entry = info;
    entry.push_back(wall_s());
    probe_cache_[url] = entry;
    save_json("probe.json", probe_cache_);
    return info;
}

// ffprobe's r_frame_rate comes from the first timestamps only: a relay that starts with a burst or a gap (an Nx Server
// stream, a go2rtc restream joining mid-GOP) reads 5 or 10 fps for a 15 fps camera, and the plan caps the analysis at
// that rate for PROBE_TTL_S. The engine counts the frames it really decodes: when that stays clearly above the probed
// rate for SRC_FPS_FIX_STATS stats in a row, the probe cache takes the measured rate and the config is re-planned.
void Core::correct_src_fps(const json& per_cam) {
    bool fixed = false;
    for (const auto& cid : run_cams) {
        auto si = stream_info.find(cid);
        auto ci = cameras.find(cid);
        json pc = per_cam.is_object() ? get_or_null(per_cam, cid.c_str()) : json();
        if (si == stream_info.end() || ci == cameras.end() || !pc.is_object()) {
            src_fps_high_.erase(cid);
            continue;
        }
        double src = py_float(get_or_null(si->second, "src_fps")).value_or(0.0);
        double dec = py_float(get_or_null(pc, "dec")).value_or(0.0);
        if (!(src > 0 && dec >= src * 1.3 + 1.0)) {
            src_fps_high_.erase(cid);
            continue;
        }
        if (++src_fps_high_[cid] < SRC_FPS_FIX_STATS) continue;
        src_fps_high_.erase(cid);
        double measured = std::round(dec);
        std::string url = py_str(get_or_null(ci->second, "rtsp_url"));
        {
            std::lock_guard<std::mutex> lk(probe_mu_);
            json cached = get_or_null(probe_cache_, url.c_str());
            if (!cached.is_array() || cached.size() < 5) continue;
            cached[3] = measured;
            probe_cache_[url] = cached;
            save_json("probe.json", probe_cache_);
        }
        si->second["src_fps"] = measured;
        LOGW(LOGN, "camera %s: decodes %.1f fps but the stream probe said %.1f: using %.0f", cid.c_str(), dec, src, measured);
        fixed = true;
    }
    if (fixed) {
        replan_ = true;
        config_changed.set();
    }
}

static bool truthy_default(const json& obj, const char* key, bool def = true) {
    const json* v = get(obj, key);
    return (!v || v->is_null()) ? def : py_truthy(*v);
}

void Core::apply_config(const json& cfg) {
    json settings = get_or_null(cfg, "settings");
    json ev_cfg = json::object();
    if (settings.is_object()) {
        json e = get_or_null(settings, "events");
        if (e.is_object()) ev_cfg = e;
    }
    std::string mode = py_str(get_or_null(ev_cfg, "image")) == "person_crop" && get_or_null(ev_cfg, "image").is_string()
                           ? "person_crop"
                           : "overview";
    int crop_max = 480;
    {
        json cm = get_or_null(ev_cfg, "crop_max_side");
        if (py_truthy(cm)) {
            auto v = py_int(cm);
            crop_max = v ? static_cast<int>(std::max(128LL, std::min(1920LL, *v))) : 480;
        }
    }
    events->set_image_mode(mode, crop_max);
    {
        // events.save_image: missing (older aiboxd) = on; events.jpeg_quality: missing / invalid = 85
        int quality = 85;
        json q = get_or_null(ev_cfg, "jpeg_quality");
        if (py_truthy(q))
            if (auto v = py_int(q)) quality = static_cast<int>(std::max(40LL, std::min(95LL, *v)));
        events->set_image_saving(truthy_default(ev_cfg, "save_image", true), quality);
    }

    auto ctx = std::make_shared<RuleContext>();
    json emps = get_or_null(cfg, "employees");
    if (emps.is_array())
        for (const json& e : emps) ctx->employees.push_back(e);
    json pls = get_or_null(cfg, "plates");
    if (pls.is_array())
        for (const json& p : pls) ctx->plates.push_back(p);
    std::vector<json> models;
    json ms = get_or_null(cfg, "models");
    if (ms.is_array())
        for (const json& m : ms)
            if (m.is_object() && py_truthy(get_or_null(m, "id"))) models.push_back(m);
    std::map<std::string, json> by_model;
    for (const json& m : models) by_model[py_str(m["id"])] = m;
    std::map<std::string, json> cams;
    json cl = get_or_null(cfg, "cameras");
    if (cl.is_array())
        for (const json& c : cl)
            if (c.is_object() && !get_or_null(c, "id").is_null()) cams[py_str(c["id"])] = c;
    std::map<std::string, std::vector<json>> rules_by_cam;
    json rl = get_or_null(cfg, "rules");
    if (rl.is_array())
        for (const json& r : rl) {
            if (!r.is_object() || !truthy_default(r, "is_enabled")) continue;
            rules_by_cam[py_str(get_or_null(r, "camera_id"))].push_back(r);
        }
    std::set<std::string> unavailable;
    for (const auto& [k, _] : engine->failed()) unavailable.insert(k);

    std::map<std::string, json> active;
    for (const auto& [cid, c] : cams)
        if (truthy_default(c, "is_active") && py_truthy(get_or_null(c, "rtsp_url")) && rules_by_cam.count(cid) &&
            !rules_by_cam[cid].empty() && (s.only_cameras.empty() || s.only_cameras.count(cid)))
            active[cid] = c;
    // product limit (the API enforces it too): at most AIBOX_MAX_CAMERAS cameras, lowest ids first
    int limit = s.max_cameras;
    if (limit > 0 && static_cast<int>(active.size()) > limit) {
        std::vector<std::string> ids;
        for (const auto& [k, _] : active) ids.push_back(k);
        auto num = [](const std::string& k) -> long long {
            bool dig = !k.empty() && std::all_of(k.begin(), k.end(), [](char c) { return c >= '0' && c <= '9'; });
            return dig && k.size() < 18 ? std::stoll(k) : (1LL << 30);
        };
        std::sort(ids.begin(), ids.end(), [&](const std::string& a, const std::string& b) {
            return std::make_pair(num(a), a) < std::make_pair(num(b), b);
        });
        ids.resize(static_cast<size_t>(limit));
        std::string joined;
        for (const auto& k : ids) joined += (joined.empty() ? "" : ",") + k;
        LOGW(LOGN, "%zu active cameras, running only %d (limit): %s", active.size(), limit, joined.c_str());
        std::map<std::string, json> keep;
        for (const auto& k : ids) keep[k] = active[k];
        active = keep;
    }
    // stream probes (cameras without codec / size), at most 8 in parallel, outside the state lock
    std::map<std::string, std::optional<std::vector<json>>> probes;
    {
        std::vector<std::pair<std::string, std::string>> need;
        for (const auto& [cid, c] : active)
            if (!(py_truthy(get_or_null(c, "codec")) && py_truthy(get_or_null(c, "width")) && py_truthy(get_or_null(c, "height"))))
                need.emplace_back(cid, py_str(c["rtsp_url"]));
        for (size_t i = 0; i < need.size(); i += 8) {
            std::vector<std::thread> ts;
            std::vector<std::optional<std::vector<json>>> res(std::min(need.size() - i, static_cast<size_t>(8)));
            for (size_t j = 0; j < res.size(); ++j) ts.emplace_back([&, j] { res[j] = probe(need[i + j].second); });
            for (auto& t : ts) t.join();
            for (size_t j = 0; j < res.size(); ++j) probes[need[i + j].first] = res[j];
        }
    }

    std::map<std::string, json> cam_cmds, used_models;
    size_t n_rules = 0;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        config = cfg;
        stream_info.clear();
        for (const auto& [cid, c] : active) {
            auto pi = probes.find(cid);
            if (pi != probes.end() && pi->second) {
                const auto& info = *pi->second;
                stream_info[cid] = {{"width", info[0]}, {"height", info[1]}, {"codec", info[2]}, {"src_fps", info[3]}};
            } else if (py_truthy(get_or_null(c, "width")) && py_truthy(get_or_null(c, "height"))) {
                stream_info[cid] = {{"width", c["width"]}, {"height", c["height"]}, {"codec", get_or_null(c, "codec")}};
            }
        }
        std::map<std::string, std::shared_ptr<CameraRules>> new_sets;
        std::map<std::string, std::pair<std::string, std::shared_ptr<Rule>>> new_objs;
        plans.clear();
        raw_rules_by_cam.clear();
        for (const auto& [cid, cam] : active) {
            const auto& raw_rules = rules_by_cam[cid];
            raw_rules_by_cam[cid] = raw_rules;
            const std::optional<std::vector<json>>* info = nullptr;
            auto pi = probes.find(cid);
            if (pi != probes.end() && pi->second) info = &pi->second;
            double src_fps = info ? py_float((**info)[3]).value_or(0.0) : 0.0;
            CameraPlan plan = plan_camera(cam, raw_rules, models, unavailable, src_fps);
            plans[cid] = plan;
            if (!plan.missing.empty()) {
                std::string m;
                for (const auto& x : plan.missing) m += (m.empty() ? "" : ", ") + x;
                LOGW(LOGN, "camera %s: no model for %s", cid.c_str(), m.c_str());
            }
            for (const auto& mid : plan.model_ids()) used_models[mid] = by_model[mid];
            json cmd = {{"cmd", "camera"}, {"id", cid}, {"url", py_str(cam["rtsp_url"])}};
            if (py_truthy(get_or_null(cam, "codec")) && py_truthy(get_or_null(cam, "width")) && py_truthy(get_or_null(cam, "height"))) {
                cmd["codec"] = cam["codec"];
                cmd["width"] = py_int(cam["width"]).value_or(0);
                cmd["height"] = py_int(cam["height"]).value_or(0);
            } else if (info) {
                cmd["width"] = (**info)[0];
                cmd["height"] = (**info)[1];
                cmd["codec"] = (**info)[2];
            }
            if (src_fps > 0) cmd["src_fps"] = src_fps;  // the engine decodes low-fps H.264 on the CPU
            std::optional<std::pair<int, int>> snap;
            for (const json& r : raw_rules) {
                const RuleTypeInfo* ti = rule_type(py_str(get_or_null(r, "type")));
                if (ti && ti->decode_snap && (!snap || ti->decode_snap->first * ti->decode_snap->second > snap->first * snap->second))
                    snap = ti->decode_snap;
            }
            // decode rate = the fastest detector of the camera; each detector runs at its own model_fps on that stream
            // (face / vehicle pipelines 20, person / fire 15: manifest fps_max, rule fps, camera fps, source rate)
            cmd["fps"] = plan.fps > 0 ? plan.fps : AUTO_FPS_MAX;
            cmd["model_fps"] = plan.model_fps_json();
            cmd["models"] = plan.models;
            cmd["crop_models"] = plan.crop_models;
            cmd["lowfps_models"] = plan.lowfps_models;
            cmd["classes"] = plan.classes_json();
            cmd["conf"] = plan.conf;
            if (snap) cmd["snap"] = {snap->first, snap->second};  // more decoded pixels than the engine default
            if (auto pint = plate_interval(raw_rules)) cmd["plate_interval_s"] = *pint;
            if (!plan.model_ids().empty()) cam_cmds[cid] = cmd;
            std::vector<std::shared_ptr<Rule>> objs;
            for (const json& r : raw_rules) {
                std::string rid = py_str(get_or_null(r, "id"));
                json sigj = json::object();
                for (const char* k : {"type", "camera_id", "config", "requires", "name"}) sigj[k] = get_or_null(r, k);
                std::string sig = sigj.dump();  // sorted keys, like json.dumps(sort_keys=True)
                std::shared_ptr<Rule> obj;
                auto old = rule_objs.find(rid);
                if (old != rule_objs.end() && old->second.first == sig) {
                    obj = old->second.second;
                    obj->set_context(ctx);
                } else {
                    std::unique_ptr<Rule> built;
                    try {  // a bad config value must not abort the whole config apply
                        built = build_rule(r, ctx);
                    } catch (const std::exception& exc) {
                        LOGE(LOGN, "rule %s: bad config (%s): not run", rid.c_str(), exc.what());
                    }
                    if (!built) continue;
                    obj = std::shared_ptr<Rule>(std::move(built));
                }
                obj->counters = counters;
                if (auto* fa = dynamic_cast<FaceAttendance*>(obj.get())) fa->attendance = attendance;
                new_objs[rid] = {sig, obj};
                objs.push_back(obj);
            }
            // Face rules follow the face pipeline's detector: with head_det on this camera they look at head boxes
            // only, so the person boxes of a coco6 function on the same camera (intrusion, counting...) are neither
            // voted on, face-cropped nor labelled "Người lạ". No head detector: person boxes stay the fallback.
            bool head_boxes = false;
            for (const auto& kv : plan.classes)
                head_boxes = head_boxes || std::find(kv.second.begin(), kv.second.end(), "head") != kv.second.end();
            if (head_boxes)
                for (auto& o : objs)
                    if (dynamic_cast<FaceVoting*>(o.get()) && o->classes.count("head")) o->classes.erase("person");
            auto rs = std::make_shared<CameraRules>(cid, objs);
            // a vehicle:attr model in the plan: young car tracks wait for their brand / colour / seats (LiveView "pending")
            for (const auto& mid : plan.crop_models) {
                json prov = get_or_null(by_model[mid], "provides");
                if (prov.is_array())
                    for (const json& p : prov) rs->attrs_expected = rs->attrs_expected || p == "vehicle:attr";
            }
            auto old_rs = rule_sets.find(cid);
            if (old_rs != rule_sets.end()) rs->adopt_history(*old_rs->second);  // keep the track history
            new_sets[cid] = rs;
        }
        // EVERY model of the config goes to the engine: the API marks a model available only once reported loaded
        for (const json& m : models) used_models.emplace(py_str(m["id"]), m);
        cameras = cams;
        rule_sets = new_sets;
        rule_objs = new_objs;
        // a camera no longer run (AI turned off, camera removed) has no state: not "down" in the status
        run_cams.clear();
        best_shot_cams.clear();
        for (const auto& [k, _] : cam_cmds) {
            run_cams.insert(k);
            json flag = get_or_null(cams[k], "nx_best_shot");
            if (flag.is_boolean() && flag.get<bool>()) best_shot_cams.insert(k);
        }
        track_shots->retain(best_shot_cams);  // the held snaps of a camera dropped / no longer Nx are released
        for (auto it = cam_state.begin(); it != cam_state.end();) {
            if (!run_cams.count(it->first)) {
                down_since.erase(it->first);
                it = cam_state.erase(it);
            } else {
                ++it;
            }
        }
        n_rules = new_objs.size();
    }
    std::map<std::string, json> model_cmds;
    for (const auto& [mid, m] : used_models) model_cmds[mid] = model_command(m, s.models_dir);
    engine->apply(model_cmds, cam_cmds);
    std::string cl_s, ml_s;
    for (const auto& [k, _] : cam_cmds) cl_s += (cl_s.empty() ? "" : ", ") + k;
    for (const auto& [k, _] : model_cmds) ml_s += (ml_s.empty() ? "" : ", ") + k;
    LOGI(LOGN, "config v%s: %zu cameras running (%s), %zu rules, models %s", py_str(get_or_null(cfg, "version")).c_str(),
         cam_cmds.size(), cl_s.empty() ? "-" : cl_s.c_str(), n_rules, ml_s.empty() ? "-" : ml_s.c_str());
}

// ------------------------------------------------------------------ engine sync
void Core::sync_skip_crop(const std::string& cam, const CameraRules& rs) {
    // identified tracks: no more face det / embedding; resent every skip_resend_s (an engine camera restart forgets)
    if (rs.face_rules.empty()) return;
    double now = clock();
    for (const auto& cls : FACE_CLASSES) {
        auto tracks = rs.known_tracks(cls);
        auto key = std::make_pair(cam, cls);
        auto it = skip_sent_.find(key);
        if (it != skip_sent_.end() && it->second.first == tracks && now - it->second.second < skip_resend_s) continue;
        if (engine->send({{"cmd", "skip_crop"}, {"id", cam}, {"cls", cls}, {"tracks", tracks}}))
            skip_sent_[key] = {tracks, now};
    }
}

void Core::sync_crop_only(const std::string& cam, CameraRules* rs, const std::vector<Obj>& objs) {
    auto& prev = only_sent_[cam];
    std::map<std::string, std::optional<std::vector<int>>> want;
    if (rs) {
        auto w = rs->crop_only(objs);
        if (w) want = *w;
    }
    double now = clock();
    std::set<std::string> classes;
    for (const auto& [c, _] : want) classes.insert(c);
    for (const auto& [c, _] : prev) classes.insert(c);
    for (const auto& c : classes) {
        auto wi = want.find(c);
        std::optional<std::vector<int>> tracks = wi == want.end() ? std::nullopt : wi->second;
        auto pi = prev.find(c);
        bool have_old = pi != prev.end();
        if (!tracks && (!have_old || !pi->second.first)) continue;  // unrestricted, and the engine already knows
        if (have_old && pi->second.first == tracks && (!tracks || now - pi->second.second < skip_resend_s)) continue;
        json cmd = {{"cmd", "crop_only"}, {"id", cam}, {"cls", c}, {"tracks", tracks ? json(*tracks) : json()}};
        if (engine->send(cmd)) prev[c] = {tracks, now};
    }
}

void Core::sync_shots(const std::string& cam, CameraRules& rs, const Attr* attr) {
    auto [want, drop] = rs.take_shots();
    for (const auto& req : drop) engine->discard_snap(req);
    for (const auto& [rule, key] : want) {
        // best-moment shots are event images only: none while this rule's images are off (events.save_image /
        // config.save_image). The rule then has no shot for the track, and its event is sent without an image.
        // An Nx camera in Nx mode (nx_best_shot) keeps them: the plate's best moment is its Nx best shot
        if (!rule->save_image.value_or(events->save_images()) && !events->best_shot_camera(cam)) continue;
        ++shot_n_;
        std::string req = "shot-" + cam + "-" + py_str(rule->id) + "-" + key.cls + "-" + std::to_string(key.track) + "-" +
                          std::to_string(shot_n_);
        engine->send_snap(cam, req);
        json box;
        std::optional<TrackKey> track;
        if (attr) {
            json b = get_or_null(attr->raw, "box");
            if (b.is_object()) box = b;
            if (attr->cls && !attr->cls->empty()) track = TrackKey{*attr->cls, attr->track};
        }
        long long ts = (attr && attr->ts && *attr->ts) ? *attr->ts : rs.last_ts;
        rule->set_shot(key, req, ts, box, track);
    }
}

std::optional<BBox> Core::box_at(const std::string& cam, const std::vector<TrackKey>& keys, long long ts) {
    std::shared_ptr<CameraRules> rs;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        auto it = rule_sets.find(cam);
        if (it == rule_sets.end()) return std::nullopt;
        rs = it->second;
    }
    return rs->box_at(keys, ts);
}

void Core::emit(const Event& ev) {
    // an object event of an Nx camera carries the Nx best shot of its own track (track_id of the event, see
    // EventPipeline::submit): that track gets no second one from the track shots. The other tracks of the vehicle
    // (ev.keys: ID switches, a car / motorbike pair) are other Nx tracks: they keep their own track shot.
    if (best_shot_cams.count(ev.camera_id) && ev.cls && !ev.cls->empty() && ev.track)
        track_shots->covered(ev.camera_id, {{*ev.cls, *ev.track}}, ev.ts);
    if (event_sink)
        event_sink(ev);
    else
        events->submit(ev);
}

// ------------------------------------------------------------------ engine messages (engine reader thread)
void Core::on_message(const Message& msg) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (const auto* b = std::get_if<Boxes>(&msg)) {
        auto it = rule_sets.find(b->cam);
        std::shared_ptr<CameraRules> rs = it == rule_sets.end() ? nullptr : it->second;
        if (rs)
            for (const auto& ev : rs->on_boxes(*b)) emit(ev);
        std::vector<const Obj*> shown;
        auto payload = liveview.build(*b, rs.get(), clock(), &shown);
        // shadow (no-post) mode does not publish: the real runner owns the LiveView topics. Live output "stream": the
        // boxes are drawn into the osd/<camera> video instead, no metadata.
        if (payload && !s.no_post && s.live_output == "mqtt") plane->publish_live(b->cam, *payload);
        // Nx: every track displayed gets a best shot (the ones without an event from here, when they end)
        if (!s.no_post && best_shot_cams.count(b->cam)) track_shots->observe(b->cam, b->ts, shown, clock());
        if (rs) {
            sync_skip_crop(b->cam, *rs);  // also when no face attrs arrive (skipped tracks send none)
            sync_shots(b->cam, *rs);
        }
        sync_crop_only(b->cam, rs.get(), b->objs);
    } else if (const auto* a = std::get_if<Attr>(&msg)) {
        auto it = rule_sets.find(a->cam);
        if (it != rule_sets.end()) {
            auto rs = it->second;
            for (const auto& ev : rs->on_attr(*a)) emit(ev);
            sync_shots(a->cam, *rs, a);
            sync_skip_crop(a->cam, *rs);
        }
    } else if (const auto* c = std::get_if<CamState>(&msg)) {
        if (!run_cams.count(c->cam)) {  // the engine stopping a camera the config dropped
            cam_state.erase(c->cam);
            down_since.erase(c->cam);
            return;
        }
        auto it = cam_state.find(c->cam);
        json prev = it == cam_state.end() ? json() : get_or_null(it->second, "up");
        cam_state[c->cam] = {{"up", c->up}, {"restarts", c->restarts}, {"error", c->error ? json(*c->error) : json()}};
        if (c->up)
            down_since.erase(c->cam);
        else if (prev.is_boolean() && prev.get<bool>())
            down_since[c->cam] = clock();
        if (prev.is_null() || prev.get<bool>() != c->up) {
            if (c->up)
                LOGI(LOGN, "camera %s up (restarts %d)", c->cam.c_str(), c->restarts);
            else
                LOGW(LOGN, "camera %s down (restarts %d)", c->cam.c_str(), c->restarts);
        }
    } else if (const auto* st = std::get_if<Stat>(&msg)) {
        last_stat = st->data;
        // measured NPU cost of the cameras the config runs (their current plan)
        json pcs = get_or_null(last_stat, "per_cam");
        std::map<std::string, std::pair<double, bool>> sample;
        std::map<std::string, std::string> sigs;
        for (const auto& cid : run_cams) {
            auto pl = plans.find(cid);
            if (pl == plans.end() || pl->second.model_ids().empty()) continue;
            sigs[cid] = plan_sig(pl->second);
            json pc = pcs.is_object() ? get_or_null(pcs, cid.c_str()) : json();
            if (pc.is_object() && pc.contains("npu_ms") && pc["npu_ms"].is_number())
                sample[cid] = {pc["npu_ms"].get<double>(), py_float(get_or_null(pc, "proc")).value_or(0.0) > 0};
        }
        npu_hist.add(wall_s(), sample, sigs);
        correct_src_fps(pcs);
    } else if (const auto* m = std::get_if<ModelsMsg>(&msg)) {
        std::string loaded, failed;
        for (const auto& x : m->loaded) loaded += (loaded.empty() ? "" : ", ") + x;
        for (const auto& [k, _] : m->failed) failed += (failed.empty() ? "" : ", ") + k;
        LOGI(LOGN, "engine models loaded=[%s] failed=[%s]", loaded.c_str(), failed.c_str());
        if (!m->failed.empty() && m->failed != failed_seen_) {
            failed_seen_ = m->failed;
            replan_ = true;  // re-plan without the failed models (another model may provide the capability)
            config_changed.set();
        }
    }
}

// ------------------------------------------------------------------ status
json Core::status() {
    json out = status_locked();
    // the subsystems' own metrics outside mu_: they list their spool folders (events pending / rejected, counters,
    // attendance) and the box's root file system is an SD card whose ext4 journal stalls for seconds under event
    // writes - with mu_ held, the engine reader thread (on_message) waited and the LiveView boxes came 1-8 s late in
    // bursts (2026-11-25, pi5)
    out["events"] = events->metrics();
    out["track_shots"] = track_shots->metrics();
    out["attendance"] = attendance->metrics();
    out["counters"] = counters->metrics();
    out["counters_today"] = counters->today_all(wall_ms());
    out["mqtt"] = {{"connected", mqtt->connected()}, {"published", mqtt->published()}, {"dropped", mqtt->dropped()}};
    out["control_plane"] = {{"name", plane->name()}, {"metrics", plane->metrics()}};
    return out;
}

json Core::status_locked() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    json per_cam = get_or_null(last_stat, "per_cam");
    if (!per_cam.is_object()) per_cam = json::object();
    std::set<std::string> ids;
    for (const auto& [k, _] : plans) ids.insert(k);
    for (const auto& [k, _] : cam_state) ids.insert(k);
    auto running_ids = engine->camera_ids();
    json cams = json::object();
    for (const auto& cid : ids) {
        json st = cam_state.count(cid) ? cam_state[cid] : json::object();
        json pc = get_or_null(per_cam, cid.c_str());
        if (!pc.is_object()) pc = json::object();
        auto ds = down_since.find(cid);
        bool grace = ds != down_since.end() && clock() - ds->second < CAM_DOWN_GRACE_S;
        json c = {{"up", py_truthy(get_or_null(st, "up")) || grace},
                  {"fps", pc.contains("proc") ? pc["proc"] : json(0)},
                  {"decoded_fps", pc.contains("dec") ? pc["dec"] : json(0)},
                  {"restarts", st.contains("restarts") ? st["restarts"] : json(0)},
                  {"error", get_or_null(st, "error")},
                  {"running", running_ids.count(cid) > 0}};
        auto si = stream_info.find(cid);
        if (si != stream_info.end() && py_truthy(si->second)) {
            json src = get_or_null(si->second, "src_fps");
            c["codec"] = get_or_null(si->second, "codec");
            c["width"] = get_or_null(si->second, "width");
            c["height"] = get_or_null(si->second, "height");
            c["stream_fps"] = pc.contains("dec") ? pc["dec"] : json(0);
            c["src_fps"] = py_truthy(src) ? src : json(0);
        }
        // detector -> frames/s it actually ran on (engine), next to the planned rates
        if (pc.contains("models") && pc["models"].is_object()) c["model_fps"] = pc["models"];
        auto pl = plans.find(cid);
        if (pl != plans.end() && !pl->second.model_fps.empty()) c["model_fps_plan"] = pl->second.model_fps_json();
        if (pc.contains("npu_ms")) c["npu_ms"] = pc["npu_ms"];
        // the NPU budget (aiboxd) uses the measured p95 instead of its estimate once a full window of the same models
        // and rates is there
        if (pl != plans.end()) {
            if (auto m = npu_hist.report(cid, plan_sig(pl->second))) {
                std::vector<std::string> mids = pl->second.model_ids();
                std::sort(mids.begin(), mids.end());
                (*m)["models"] = mids;
                (*m)["model_fps"] = pl->second.model_fps_json();
                c["npu_measured"] = *m;
            }
        }
        cams[cid] = c;
    }
    json rules = json::object();
    for (const auto& [cid, plan] : plans) {
        auto rs = rule_sets.find(cid);
        std::set<std::string> done;
        if (rs != rule_sets.end())
            for (const auto& r : rs->second->rules) {
                std::string rid = py_str(r->id);
                auto mi = plan.rules_missing.find(rid);
                rules[rid] = {{"camera_id", cid}, {"type", r->type}, {"active", r->was_active},
                              {"missing", mi == plan.rules_missing.end() ? std::vector<std::string>{} : mi->second}};
                done.insert(rid);
            }
        // rules of the config without a rule object (unknown type, or a config the rule could not be built from):
        // reported idle so the web does not show them as running
        for (const json& r : raw_rules_by_cam[cid]) {
            std::string rid = py_str(get_or_null(r, "id"));
            if (done.count(rid)) continue;
            auto mi = plan.rules_missing.find(rid);
            rules[rid] = {{"camera_id", cid}, {"type", py_str(get_or_null(r, "type"))}, {"active", false},
                          {"missing", mi == plan.rules_missing.end() ? std::vector<std::string>{} : mi->second},
                          {"not_implemented", true}};
        }
    }
    json eng = json::object();
    for (auto it = last_stat.begin(); it != last_stat.end(); ++it)
        if (it.key() != "per_cam") eng[it.key()] = it.value();
    eng["running"] = engine->running();
    eng["restarts"] = engine->restarts();
    json failed = json::object();
    for (const auto& [k, v] : engine->failed()) failed[k] = v;
    return {{"ts", iso_utc_now()},
            {"runner_version", CORE_VERSION},
            {"no_post", s.no_post},
            {"config_version", get_or_null(config, "version")},
            {"engine", eng},
            {"cameras", cams},
            {"models_loaded", engine->loaded()},
            {"models_failed", failed},
            {"rules", rules}};
}

// ------------------------------------------------------------------ loops
void Core::config_loop() {
    while (!stop_event.is_set()) {
        bool fired = config_changed.wait(config_ok_at ? s.config_poll_s : 10.0);
        if (stop_event.is_set()) return;
        if (fired) {
            config_changed.clear();
            if (replan_.exchange(false)) {  // engine failed to load a model: re-plan the current config
                json cfg;
                {
                    std::lock_guard<std::recursive_mutex> lk(mu_);
                    cfg = config;
                }
                try {
                    if (py_truthy(cfg)) apply_config(cfg);
                } catch (const std::exception& e) {
                    LOGE(LOGN, "replan failed: %s", e.what());
                }
                continue;
            }
            stop_event.wait(0.5);  // debounce bursts of changes
            config_changed.clear();
        }
        try {
            refresh_config();
        } catch (const std::exception& e) {
            LOGE(LOGN, "config refresh failed: %s", e.what());
        }
    }
}

void Core::status_loop() {
    while (!stop_event.wait(s.status_interval_s)) {
        json st;
        try {
            st = status();
        } catch (const std::exception& e) {
            LOGE(LOGN, "status failed: %s", e.what());
            continue;
        }
        try {
            if (!s.no_post) plane->post_status(st);
        } catch (const std::exception& exc) {
            LOGD(LOGN, "status post failed: %s", exc.what());
        }
        save_json("health.json", st);
        register_osd_streams();
        if (clock() - npu_hist_saved >= 300) {
            json h;
            {
                std::lock_guard<std::recursive_mutex> lk(mu_);
                h = npu_hist.to_json();
            }
            save_json("npu_history.json", h);
            npu_hist_saved = clock();
        }
        track_shots->sweep(clock());  // tracks of a camera that stopped sending frames end
        sweep_shots(s.snap_dir, SHOT_MAX_AGE_S, [this](const std::string& req) { return engine && engine->snap_pending(req); });
    }
}

// go2rtc refuses an RTSP push to a stream it does not know, and a stream whose source is its own URL dials itself
// for every viewer (the viewer hangs). So each camera's osd/<id> gets a source that fails at once (port 1): viewers
// fall through to the engine's push. PATCH = in go2rtc's memory only, nothing in go2rtc.yaml; repeated every status
// round (also brings the streams back after a go2rtc restart; on an existing stream it changes nothing).
void Core::register_osd_streams() {
    if (s.live_output != "stream" || s.no_post) return;
    std::set<std::string> cams;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        cams = run_cams;
    }
    auto enc = [](const std::string& v) {
        std::string o;
        char b[4];
        for (unsigned char c : v) {
            if (std::isalnum(c) || c == '-' || c == '_' || c == '.') o += static_cast<char>(c);
            else { std::snprintf(b, sizeof b, "%%%02X", c); o += b; }
        }
        return o;
    };
    for (const auto& cid : cams) {
        const std::string url = s.go2rtc_api + "/api/streams?name=" + enc("osd/" + cid) + "&src=" +
                                enc("rtsp://127.0.0.1:1/osd-push-only");
        try {
            HttpResponse r = http_request("PATCH", url, nullptr, {}, 3.0);
            if (r.status >= 300) LOGW(LOGN, "go2rtc osd/%s: HTTP %d", cid.c_str(), r.status);
        } catch (const std::exception& e) {
            LOGW(LOGN, "go2rtc osd/%s: %s", cid.c_str(), e.what());
            return;  // go2rtc down: next round
        }
    }
}

void Core::faces_loop() {
    while (!stop_event.wait(s.faces_poll_s)) {
        try {
            faces_round();
        } catch (const std::exception& exc) {
            LOGE(LOGN, "face enrollment failed: %s", exc.what());
        }
    }
}

void Core::faces_round() {
    {
        auto loaded = engine->loaded();
        std::vector<json> models;
        {
            std::lock_guard<std::recursive_mutex> lk(mu_);
            json ms = get_or_null(config, "models");
            if (ms.is_array())
                for (const json& m : ms) models.push_back(m);
        }
        std::string model_id;
        for (const json& m : embedding_models(models)) {
            std::string id = py_str(get_or_null(m, "id"));
            if (std::find(loaded.begin(), loaded.end(), id) != loaded.end()) {
                model_id = id;
                break;
            }
        }
        if (model_id.empty()) return;  // no embedding model loaded: the API keeps the photos pending
        try {
            int posted = 0;
            while (!stop_event.is_set()) {  // drain the queue (100 employees x 2 photos = 10 batches)
                int n = faces->run_once(model_id);
                posted += n;
                if (n < faces->batch) break;
            }
            if (posted) config_changed.set();  // pick up the new employee embeddings
        } catch (const ApiError& exc) {
            LOGD(LOGN, "face enrollment: %s", exc.what());
        } catch (const std::exception& exc) {
            LOGE(LOGN, "face enrollment failed: %s", exc.what());
        }
    }
}

void Core::attendance_loop() {
    while (!stop_event.wait(s.attendance_interval_s)) {
        try {
            attendance->flush();
        } catch (const std::exception& e) {
            LOGE(LOGN, "attendance flush failed: %s", e.what());
        }
    }
}

void Core::counters_loop() {
    while (!stop_event.wait(s.counters_interval_s)) {
        try {
            counters->flush();
        } catch (const std::exception& e) {
            LOGE(LOGN, "counter flush failed: %s", e.what());
        }
    }
}

void Core::run() {
    mqtt->start();
    plane->start();
    events->start();
    track_shots->start();
    if (own_engine_) own_engine_->start();
    try {
        refresh_config();
    } catch (const std::exception& e) {
        LOGE(LOGN, "config refresh failed: %s", e.what());
    }
    LOGI(LOGN, "live output: %s", s.live_output == "stream" ? "stream (engine osd/<camera> video, no LiveView MQTT)"
                                                              : "mqtt (LiveView box metadata)");
    register_osd_streams();
    threads_.emplace_back([this] { config_loop(); });
    threads_.emplace_back([this] { status_loop(); });
    if (!s.no_post && plane->box_features()) threads_.emplace_back([this] { faces_loop(); });  // posts embeddings
    threads_.emplace_back([this] { attendance_loop(); });
    threads_.emplace_back([this] { counters_loop(); });
    stop_event.wait_forever();
}

void Core::shutdown() {
    LOGI(LOGN, "shutting down");
    stop_event.set();
    config_changed.set();
    if (own_engine_) own_engine_->stop();
    for (auto& t : threads_)
        if (t.joinable()) t.join();
    threads_.clear();
    track_shots->join();
    save_json("npu_history.json", npu_hist.to_json());
    events->join();
    try {  // the current partial minute too; whatever the API does not take stays spooled for the next start
        counters->flush(std::nullopt, true);
    } catch (const std::exception& e) {
        LOGE(LOGN, "final counter flush failed: %s", e.what());
    }
    try {
        attendance->flush();
    } catch (const std::exception& e) {
        LOGE(LOGN, "final attendance flush failed: %s", e.what());
    }
    mqtt->close();
    plane->close();
}

}  // namespace aibox
