#include "settings.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "util.hpp"

extern char** environ;

namespace aibox {

const char* DEFAULT_ENV_FILE = "/etc/aibox/aibox.env";

std::map<std::string, std::string> read_env_file(const std::string& path) {
    std::map<std::string, std::string> out;
    std::string text;
    if (!read_file(path, text)) return out;
    std::istringstream ss(text);
    std::string line;
    while (std::getline(ss, line)) {
        line = strip(line);
        if (line.empty() || line[0] == '#' || line.find('=') == std::string::npos) continue;
        if (starts_with(line, "export ")) line = strip(line.substr(7));
        size_t eq = line.find('=');
        std::string key = strip(line.substr(0, eq));
        std::string value = strip(line.substr(eq + 1));
        if (value.size() >= 2 && value.front() == value.back() && (value[0] == '"' || value[0] == '\''))
            value = value.substr(1, value.size() - 2);
        out[key] = value;
    }
    return out;
}

static const char* USAGE =
    "usage: aibox-core [--env-file F] [--api-url URL] [--engine-cmd CMD] [--fake-engine PY] [--models-dir D]\n"
    "                  [--spool-dir D] [--snap-dir D] [--mqtt-host H] [--mqtt-port N] [--no-mqtt] [--log-level L]\n"
    "                  [--no-post | --dry-run] [--cameras ID,ID,...]";

Settings Settings::load(const std::vector<std::string>& argv, const std::map<std::string, std::string>* environ_in) {
    std::map<std::string, std::string> args;
    bool no_mqtt = false, no_post = false;
    for (size_t i = 0; i < argv.size(); ++i) {
        std::string a = argv[i];
        if (a == "--no-mqtt") {
            no_mqtt = true;
            continue;
        }
        if (a == "--no-post" || a == "--dry-run") {
            no_post = true;
            continue;
        }
        if (a == "-h" || a == "--help") throw std::invalid_argument(USAGE);
        std::string val;
        size_t eq = a.find('=');
        if (starts_with(a, "--") && eq != std::string::npos) {
            val = a.substr(eq + 1);
            a = a.substr(0, eq);
        } else if (i + 1 < argv.size()) {
            val = argv[++i];
        } else {
            throw std::invalid_argument(std::string(USAGE) + "\nmissing value for " + a);
        }
        static const char* known[] = {"--env-file",  "--api-url",   "--engine-cmd", "--fake-engine", "--models-dir",
                                      "--spool-dir", "--snap-dir",  "--mqtt-host",  "--mqtt-port",   "--log-level",
                                      "--cameras"};
        bool ok = false;
        for (const char* k : known) ok = ok || a == k;
        if (!ok) throw std::invalid_argument(std::string(USAGE) + "\nunknown argument " + a);
        args[a.substr(2)] = val;
    }
    auto arg = [&](const char* k) -> std::optional<std::string> {
        auto it = args.find(k);
        if (it == args.end() || it->second.empty()) return std::nullopt;
        return it->second;
    };

    std::map<std::string, std::string> env = read_env_file(arg("env-file").value_or(DEFAULT_ENV_FILE));
    if (environ_in) {
        for (const auto& [k, v] : *environ_in) env[k] = v;  // process env wins over the file
    } else {
        for (char** e = environ; e && *e; ++e) {
            const char* eq = std::strchr(*e, '=');
            if (eq) env[std::string(*e, eq - *e)] = eq + 1;
        }
    }
    auto mode_it = env.find("AIBOX_MODE");
    if (mode_it != env.end() && mode_it->second == "central") {  // central.env over aibox.env, the process env over both
        auto cit = env.find("AIBOX_CENTRAL_ENV");
        for (const auto& [k, v] : read_env_file(cit != env.end() ? cit->second : "/etc/aibox/central.env"))
            if (!environ_in || !environ_in->count(k)) env[k] = v;
        if (!environ_in)
            for (char** e = environ; e && *e; ++e) {
                const char* eq = std::strchr(*e, '=');
                if (eq) env[std::string(*e, eq - *e)] = eq + 1;
            }
    }
    auto g = [&](std::initializer_list<const char*> names) -> std::optional<std::string> {
        for (const char* n : names) {
            auto it = env.find(n);
            if (it != env.end() && !it->second.empty()) return it->second;
        }
        return std::nullopt;
    };

    Settings s;
    s.api_url = arg("api-url").value_or(g({"AIBOX_API_URL"}).value_or(s.api_url));
    while (!s.api_url.empty() && s.api_url.back() == '/') s.api_url.pop_back();
    s.worker_token = g({"AIBOX_WORKER_TOKEN"});
    s.username = g({"AI_WORKER_USERNAME", "AIBOX_WORKER_USERNAME"});
    s.password = g({"AI_WORKER_PASSWORD", "AIBOX_WORKER_PASSWORD"});
    s.mqtt_host = arg("mqtt-host").value_or(g({"AIBOX_MQTT_HOST"}).value_or(s.mqtt_host));
    s.mqtt_port = std::stoi(arg("mqtt-port").value_or(g({"AIBOX_MQTT_PORT"}).value_or(std::to_string(s.mqtt_port))));
    s.mqtt_user = g({"MQTT_USERNAME", "AIBOX_MQTT_USER"});
    s.mqtt_pass = g({"MQTT_PASSWORD", "AIBOX_MQTT_PASS"});
    std::string prefix = g({"MQTT_TOPIC_PREFIX", "AIBOX_MQTT_TOPIC_PREFIX"}).value_or(s.topic_prefix);
    while (!prefix.empty() && prefix.front() == '/') prefix.erase(0, 1);
    while (!prefix.empty() && prefix.back() == '/') prefix.pop_back();
    s.topic_prefix = prefix;
    s.mqtt_enabled = !no_mqtt;
    s.no_post = no_post;
    if (auto cams = arg("cameras")) {
        std::string c = *cams;
        size_t i = 0;
        while (i <= c.size()) {
            size_t j = c.find(',', i);
            if (j == std::string::npos) j = c.size();
            std::string id = strip(c.substr(i, j - i));
            if (!id.empty()) s.only_cameras.insert(id);
            i = j + 1;
        }
    }
    if (auto fe = arg("fake-engine")) {
        s.engine_cmd = {"python3", *fe};
    } else if (auto ec = arg("engine-cmd")) {
        s.engine_cmd = shlex_split(*ec);
    } else {
        s.engine_cmd = {g({"AIBOX_ENGINE_BIN"}).value_or(s.engine_cmd[0])};
    }
    s.models_dir = arg("models-dir").value_or(g({"AIBOX_MODELS_DIR"}).value_or(s.models_dir));
    s.spool_dir = arg("spool-dir").value_or(g({"AIBOX_SPOOL_DIR"}).value_or(s.spool_dir));
    std::string mc = g({"AIBOX_MAX_CAMERAS", "MAX_CAMERAS"}).value_or(std::to_string(s.max_cameras));
    s.max_cameras = mc.empty() ? 0 : std::stoi(mc);
    s.snap_dir = arg("snap-dir").value_or(g({"AIBOX_SNAP_DIR"}).value_or(s.snap_dir));
    std::string lvl = arg("log-level").value_or(g({"AIBOX_LOG_LEVEL"}).value_or(s.log_level));
    for (char& c : lvl) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    s.log_level = lvl;
    std::string lo = g({"AIBOX_LIVE_OUTPUT"}).value_or(s.live_output);
    for (char& c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lo != "mqtt" && lo != "stream") throw std::invalid_argument("AIBOX_LIVE_OUTPUT must be mqtt or stream, not " + lo);
    s.live_output = lo;
    s.osd_fps = std::stod(g({"AIBOX_OSD_FPS"}).value_or("15"));
    s.osd_kbps = std::stoi(g({"AIBOX_OSD_KBPS"}).value_or("4000"));
    s.osd_height = std::max(0, std::stoi(g({"AIBOX_OSD_HEIGHT"}).value_or("0")));
    s.go2rtc_api = g({"GO2RTC_API_URL"}).value_or(s.go2rtc_api);
    s.npu_history_min = std::max(10, std::stoi(g({"AIBOX_NPU_HISTORY_MIN"}).value_or("1440")));
    while (!s.go2rtc_api.empty() && s.go2rtc_api.back() == '/') s.go2rtc_api.pop_back();
    // the real engine gets the live output (a fake / custom engine command is left as given)
    if (!arg("fake-engine") && !arg("engine-cmd")) {
        if (s.live_output == "stream") {
            for (std::string a : {std::string("--osd-cams"), std::string("all"), std::string("--osd-fps"),
                                  std::to_string(s.osd_fps), std::string("--osd-kbps"), std::to_string(s.osd_kbps)})
                s.engine_cmd.push_back(a);
            if (s.osd_height > 0) {
                s.engine_cmd.push_back("--osd-height");
                s.engine_cmd.push_back(std::to_string(s.osd_height));
            }
        } else {
            s.engine_cmd.push_back("--osd-cams");
            s.engine_cmd.push_back("none");
        }
    }
    std::string mode = g({"AIBOX_MODE"}).value_or("box");
    if (mode != "box" && mode != "central") throw std::invalid_argument("AIBOX_MODE must be box or central, not " + mode);
    s.mode = mode;
    if (mode == "central") {  // own state (event spool, config cache, ids) and no local broker (the web stack is off)
        s.spool_dir += "/central";
        s.mqtt_enabled = false;
    }
    s.env = std::move(env);
    return s;
}

}  // namespace aibox
