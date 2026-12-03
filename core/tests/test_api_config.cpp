// Port of runner/tests/test_api_config.py.
#include "api.hpp"
#include "faces.hpp"
#include "helpers.hpp"
#include "mock_http.hpp"
#include "settings.hpp"

using namespace t;

TEST_CASE("login_and_relogin_on_401") {
    std::vector<std::string> calls;
    int token_n = 0;
    MockHttp srv([&](const MockRequest& r) -> std::pair<int, std::string> {
        calls.push_back(r.path);
        if (r.path == "/api/v1/auth/login") {
            json body = json::parse(r.body);
            CHECK(body == json{{"username", "ai-worker"}, {"password", "pw"}});
            ++token_n;
            return {200, json{{"access_token", "t" + std::to_string(token_n)}, {"token_type", "bearer"}}.dump()};
        }
        if (r.headers.at("authorization") == "Bearer t1") return {401, ""};
        return {200, R"({"version": 7, "cameras": [], "rules": []})"};
    });
    ApiClient api(srv.url(), std::nullopt, std::string("ai-worker"), std::string("pw"));
    CHECK(api.get_config()["version"] == 7);
    CHECK(calls == std::vector<std::string>{"/api/v1/auth/login", "/api/v1/runtime/config", "/api/v1/auth/login",
                                            "/api/v1/runtime/config"});
}

TEST_CASE("static_token_and_errors") {
    MockHttp srv([&](const MockRequest& r) -> std::pair<int, std::string> {
        CHECK(r.headers.at("authorization") == "Bearer static");
        if (r.path == "/api/v1/events") return {422, R"({"detail": "bad"})"};
        if (r.path == "/api/v1/runtime/status") return {503, ""};
        return {200, R"({"data": [{"id": 1, "image_base64": "AA=="}]})"};
    });
    ApiClient api(srv.url(), std::string("static"), std::nullopt, std::nullopt);
    try {
        api.post_event(json::object());
        FAIL("no error");
    } catch (const ApiError& e) {
        CHECK(e.status_code == 422);
        CHECK(!e.retryable());
        CHECK(e.body.find("bad") != std::string::npos);
    }
    try {
        api.post_status(json::object());
        FAIL("no error");
    } catch (const ApiError& e) {
        CHECK(e.retryable());
    }
    auto pf = api.pending_faces();  // {data: [...]} envelope
    REQUIRE(pf.size() == 1);
    CHECK(pf[0] == json{{"id", 1}, {"image_base64", "AA=="}});
}

TEST_CASE("network_error_is_retryable") {
    std::string url;
    {
        MockHttp srv([](const MockRequest&) { return std::make_pair(200, std::string("{}")); });
        url = srv.url();
    }  // closed: connection refused
    ApiClient api(url, std::string("x"), std::nullopt, std::nullopt, 2.0);
    try {
        api.get_config();
        FAIL("no error");
    } catch (const ApiError& e) {
        CHECK(!e.status_code);
        CHECK(e.retryable());
    }
}

TEST_CASE("settings_from_env_file") {
    std::string dir = tmpdir();
    std::string env = dir + "/aibox.env";
    write_file(env,
               "# comment\nAIBOX_API_URL=http://10.0.0.1:8000/\nAI_WORKER_USERNAME=ai-worker\n"
               "AI_WORKER_PASSWORD='s3cret'\nAIBOX_MQTT_PORT=1884\nMQTT_USERNAME=aibox\nMQTT_PASSWORD=\"m p\"\n"
               "MQTT_TOPIC_PREFIX=box1\nAIBOX_ENGINE_BIN=/opt/aibox/engine/build/aibox-engine\n"
               "AIBOX_MODELS_DIR=/var/lib/aibox/models\nexport AIBOX_SPOOL_DIR=/tmp/spool\n");
    CHECK(read_env_file(env)["AI_WORKER_PASSWORD"] == "s3cret");
    std::map<std::string, std::string> env_in = {{"AIBOX_MQTT_HOST", "broker"}};
    Settings s = Settings::load({"--env-file", env}, &env_in);
    CHECK(s.api_url == "http://10.0.0.1:8000");
    CHECK(s.username == std::optional<std::string>("ai-worker"));
    CHECK(s.password == std::optional<std::string>("s3cret"));
    CHECK(s.mqtt_host == "broker");
    CHECK(s.mqtt_port == 1884);
    CHECK(s.mqtt_user == std::optional<std::string>("aibox"));
    CHECK(s.mqtt_pass == std::optional<std::string>("m p"));
    CHECK(s.topic_prefix == "box1");
    CHECK(s.engine_cmd == std::vector<std::string>{"/opt/aibox/engine/build/aibox-engine", "--osd-cams", "none"});
    CHECK(s.live_output == "mqtt");
    CHECK(s.spool_dir == "/tmp/spool");
    CHECK(s.models_dir == "/var/lib/aibox/models");
    std::map<std::string, std::string> none;
    Settings s2 = Settings::load({"--env-file", env, "--engine-cmd", "python tools/fake_engine.py", "--no-mqtt"}, &none);
    CHECK(s2.engine_cmd == std::vector<std::string>{"python", "tools/fake_engine.py"});
    CHECK(!s2.mqtt_enabled);
    CHECK_THROWS_AS(Settings::load({"--bogus", "1"}, &none), std::invalid_argument);
    // live output "stream": the engine draws + encodes, LiveView metadata stays off (core.cpp)
    std::map<std::string, std::string> stream_env = {{"AIBOX_LIVE_OUTPUT", "Stream"}, {"AIBOX_OSD_FPS", "12.5"}};
    Settings s3 = Settings::load({"--env-file", env}, &stream_env);
    CHECK(s3.live_output == "stream");
    CHECK(s3.engine_cmd == std::vector<std::string>{"/opt/aibox/engine/build/aibox-engine", "--osd-cams", "all",
                                                     "--osd-fps", std::to_string(12.5), "--osd-kbps", "4000"});
    std::map<std::string, std::string> bad_env = {{"AIBOX_LIVE_OUTPUT", "both"}};
    CHECK_THROWS_AS(Settings::load({"--env-file", env}, &bad_env), std::invalid_argument);
    rm_rf(dir);
}

namespace {
class FacesApi : public IApi {
public:
    std::string img;
    std::vector<json> posted;
    json get_config() override { return json::object(); }
    void post_status(const json&) override {}
    json post_event(const json&) override { return {}; }
    json post_counters(const json&) override { return {}; }
    json post_attendance(const json&) override { return {}; }
    std::vector<json> pending_faces() override {
        return {{{"id", 5}, {"employee_id", 1}, {"image_url", "/storage/x.jpg"}, {"image_path", img}, {"status", "pending"}},
                {{"id", 6}, {"employee_id", 1}, {"image_url", nullptr}, {"image_path", img + ".missing"}},
                {{"id", 7}, {"employee_id", 2}, {"image_path", img}}};
    }
    json post_face_embeddings(const json& items) override {
        posted.push_back(items);
        return {};
    }
    std::string get_bytes(const std::string&) override { return ""; }
};

class FacesEngine : public IEngine {
public:
    void apply(const std::map<std::string, json>&, const std::map<std::string, json>&) override {}
    std::set<std::string> camera_ids() override { return {}; }
    bool send(const json&) override { return true; }
    std::optional<Message> request(const json& cmd, double) override {
        CHECK(cmd["cmd"] == "embed");
        CHECK(cmd["model"] == "face_emb");
        EmbedResult r;
        r.req = cmd["req"];
        if (cmd["req"] == "face-5") {
            r.ok = true;
            r.vec = std::vector<double>{0.6, 0.8};
        } else {
            r.ok = false;
            r.error = "no_face";
        }
        return Message{r};
    }
    void send_snap(const std::string&, const std::string&) override {}
    std::optional<Snap> wait_snap(const std::string&, double) override { return std::nullopt; }
    void discard_snap(const std::string&) override {}
    std::vector<std::string> loaded() override { return {}; }
    std::map<std::string, std::string> failed() override { return {}; }
    bool running() override { return true; }
    int restarts() override { return 0; }
};
}  // namespace

TEST_CASE("face_enroller_payload") {
    std::string dir = tmpdir();
    FacesApi api;
    api.img = dir + "/f.jpg";
    write_file(api.img, "\xff\xd8" "fake");
    FacesEngine eng;
    FaceEnroller fe(api, eng, dir + "/snap");
    CHECK(fe.run_once("face_emb") == 3);
    REQUIRE(api.posted.size() == 1);
    CHECK(api.posted[0] == json::parse(R"([
        {"face_id": 5, "status": "ok", "embedding": [0.6, 0.8], "error": null},
        {"face_id": 6, "status": "error", "embedding": null, "error": "image not available"},
        {"face_id": 7, "embedding": null, "error": "no_face", "status": "no_face"}])"));
    CHECK(file_exists(api.img));  // the API's original photo is never deleted
    CHECK(!file_exists(dir + "/snap/face-5.jpg"));
    rm_rf(dir);
}

TEST_CASE("embedding models") {
    std::vector<json> ms = {{{"id", "a"}, {"type", "embedding"}}, {{"id", "b"}, {"provides", {"face:embed"}}},
                            {{"id", "c"}, {"provides", {"face:detect"}}}, {{"id", "d"}, {"type", "yolo_det"}}};
    CHECK(embedding_models(ms).size() == 2);
    CHECK(face_pipeline_models(ms).size() == 2);
}
