// AI Box API client, role ai-worker (port of runner/aibox_runner/api.py): login, re-login once on 401,
// {data: ...} envelope, the /runtime/* endpoints and POST /events.
#pragma once

#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "util.hpp"

namespace aibox {

class ApiError : public std::runtime_error {
public:
    explicit ApiError(const std::string& msg, std::optional<int> status = std::nullopt, std::string body_ = "")
        : std::runtime_error(msg), status_code(status), body(std::move(body_)) {}
    std::optional<int> status_code;
    std::string body;
    // 4xx = the API rejected this payload; resending the same body cannot succeed
    bool retryable() const {
        if (!status_code) return true;
        int c = *status_code;
        return c >= 500 || c == 401 || c == 403 || c == 408 || c == 429;
    }
};

json unwrap(const json& payload);  // accept bare payloads and the {data: ...} envelope

// The endpoints the core uses (ApiClient, or stubs in tests / replay).
class IApi {
public:
    virtual ~IApi() = default;
    virtual json get_config() = 0;
    virtual void post_status(const json& status) = 0;
    virtual json post_event(const json& payload) = 0;
    virtual json post_counters(const json& items) = 0;
    virtual json post_attendance(const json& items) = 0;
    virtual std::vector<json> pending_faces() = 0;
    virtual json post_face_embeddings(const json& items) = 0;
    virtual std::string get_bytes(const std::string& path_or_url) = 0;
    // Nx best shot of a track without an event (trackshots.hpp); stubs without it drop it
    virtual json post_track_shot(const json&) { return json::object(); }
};

struct HttpResponse {
    int status = 0;
    std::string body;
};

// Minimal blocking HTTP over libcurl (one easy handle per call; thread-safe).
// Throws ApiError (no status) on transport errors.
HttpResponse http_request(const std::string& method, const std::string& url, const std::string* body,
                          const std::vector<std::string>& headers, double timeout_s);

class ApiClient : public IApi {
public:
    ApiClient(std::string base_url, std::optional<std::string> token, std::optional<std::string> username,
              std::optional<std::string> password, double timeout_s = 10.0);

    json request(const std::string& method, const std::string& path, const json* body = nullptr);

    json get_config() override;
    void post_status(const json& status) override;
    json post_event(const json& payload) override;
    json post_counters(const json& items) override;
    json post_attendance(const json& items) override;
    std::vector<json> pending_faces() override;
    json post_face_embeddings(const json& items) override;
    std::string get_bytes(const std::string& path_or_url) override;
    json post_track_shot(const json& item) override;

private:
    void login_locked();
    std::string url(const std::string& path) const;

    std::string base_url_;
    std::optional<std::string> static_token_, token_, username_, password_;
    double timeout_s_;
    std::recursive_mutex mu_;
};

}  // namespace aibox
