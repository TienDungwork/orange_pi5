// Core settings from /etc/aibox/aibox.env + process environment + CLI (port of runner/aibox_runner/config.py; same
// variable names, so the same EnvironmentFile drives the Python runner and aibox-core).
#pragma once

#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace aibox {

extern const char* DEFAULT_ENV_FILE;

std::map<std::string, std::string> read_env_file(const std::string& path);

struct Settings {
    std::string api_url = "http://127.0.0.1:8000";
    std::optional<std::string> worker_token, username, password;
    double api_timeout = 10.0;
    std::string mqtt_host = "127.0.0.1";
    int mqtt_port = 1883;
    std::optional<std::string> mqtt_user, mqtt_pass;
    std::string topic_prefix = "aibox";
    bool mqtt_enabled = true;
    // shadow mode (run beside the Python runner): read the config, run the rules, build events into the own spool,
    // but POST nothing (no events, status, attendance, face embeddings) and do not enroll faces
    bool no_post = false;
    std::set<std::string> only_cameras;  // --cameras 3,4: run only these camera ids (empty = all)
    std::vector<std::string> engine_cmd = {"/opt/aibox/engine/build/aibox-engine"};
    std::string models_dir = "/var/lib/aibox/models";
    std::string spool_dir = "/var/lib/aibox/runner";
    std::string snap_dir = "/dev/shm/aibox";
    double config_poll_s = 60.0;
    double status_interval_s = 10.0;
    double faces_poll_s = 30.0;
    double counters_interval_s = 60.0;
    double attendance_interval_s = 15.0;
    int max_cameras = 16;  // product limit per box (0 = unlimited)
    double snap_timeout_s = 2.0;
    double min_display_conf = 0.3;
    // live output, one of the two (AIBOX_LIVE_OUTPUT): "mqtt" = the LiveView box metadata on MQTT (web / Nx draw the
    // boxes); "stream" = no metadata, the engine draws the boxes on the frames and encodes them on the VPU as
    // go2rtc streams osd/<camera id> (engine osd.hpp) at osd_fps / osd_kbps
    std::string live_output = "mqtt";
    double osd_fps = 15;
    int osd_kbps = 4000;
    int osd_height = 0;  // AIBOX_OSD_HEIGHT: output height (0 = camera size)
    std::string go2rtc_api = "http://127.0.0.1:1984";
    int npu_history_min = 1440;  // AIBOX_NPU_HISTORY_MIN: measured minutes per camera kept for the NPU budget (24 h)
    std::string log_level = "INFO";
    // AIBOX_MODE: "box" = config / events through aiboxd (box web); "central" = the central Smart VMS over MQTT + S3
    // (vms/vms_plane.hpp), settings VMS_* from AIBOX_CENTRAL_ENV (default /etc/aibox/central.env)
    std::string mode = "box";
    std::map<std::string, std::string> env;  // the merged environment (env files + process), for the mode settings

    // argv excludes the program name; environ = nullptr -> the process environment. Throws std::invalid_argument on
    // bad CLI usage (message = usage text).
    static Settings load(const std::vector<std::string>& argv,
                         const std::map<std::string, std::string>* environ = nullptr);
};

}  // namespace aibox
