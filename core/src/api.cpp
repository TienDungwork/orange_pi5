#include "api.hpp"

#include <curl/curl.h>

#include <memory>
#include <set>

namespace aibox {

json unwrap(const json& payload) {
    if (payload.is_object() && payload.contains("data")) {
        static const std::set<std::string> envelope = {"data", "success", "message", "status", "code"};
        bool only = true;
        for (auto it = payload.begin(); it != payload.end(); ++it)
            if (!envelope.count(it.key())) only = false;
        if (only) return payload["data"];
    }
    return payload;
}

static size_t write_cb(char* ptr, size_t size, size_t n, void* user) {
    static_cast<std::string*>(user)->append(ptr, size * n);
    return size * n;
}

static struct CurlInit {
    CurlInit() { curl_global_init(CURL_GLOBAL_DEFAULT); }
    ~CurlInit() { curl_global_cleanup(); }
} g_curl_init;

HttpResponse http_request(const std::string& method, const std::string& url, const std::string* body,
                          const std::vector<std::string>& headers, double timeout_s) {
    std::unique_ptr<CURL, void (*)(CURL*)> handle(curl_easy_init(), &curl_easy_cleanup);
    CURL* c = handle.get();
    if (!c) throw ApiError(method + " " + url + ": curl init failed");
    HttpResponse resp;
    std::unique_ptr<curl_slist, void (*)(curl_slist*)> hlist(nullptr, &curl_slist_free_all);
    for (const auto& h : headers) {
        curl_slist* old = hlist.release();
        curl_slist* n = curl_slist_append(old, h.c_str());
        hlist.reset(n ? n : old);  // on failure the old list is unchanged and still owned
        if (!n) throw ApiError(method + " " + url + ": out of memory");
    }
    curl_slist* hl = hlist.get();
    curl_easy_setopt(c, CURLOPT_URL, url.c_str());
    curl_easy_setopt(c, CURLOPT_CUSTOMREQUEST, method.c_str());
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, hl);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, write_cb);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &resp.body);
    curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, static_cast<long>(timeout_s * 1000));
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT_MS, static_cast<long>(timeout_s * 1000));
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 0L);
    if (body) {
        curl_easy_setopt(c, CURLOPT_POSTFIELDS, body->data());
        curl_easy_setopt(c, CURLOPT_POSTFIELDSIZE_LARGE, static_cast<curl_off_t>(body->size()));
    } else if (method == "GET") {
        curl_easy_setopt(c, CURLOPT_HTTPGET, 1L);
    }
    CURLcode rc = curl_easy_perform(c);
    long code = 0;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
    if (rc != CURLE_OK) throw ApiError(method + " " + url + ": " + curl_easy_strerror(rc));
    resp.status = static_cast<int>(code);
    return resp;
}

ApiClient::ApiClient(std::string base_url, std::optional<std::string> token, std::optional<std::string> username,
                     std::optional<std::string> password, double timeout_s)
    : base_url_(std::move(base_url)),
      static_token_(token),
      token_(token),
      username_(std::move(username)),
      password_(std::move(password)),
      timeout_s_(timeout_s) {
    while (!base_url_.empty() && base_url_.back() == '/') base_url_.pop_back();
}

std::string ApiClient::url(const std::string& path) const {
    if (starts_with(path, "http://") || starts_with(path, "https://")) return path;
    return base_url_ + (starts_with(path, "/") ? "" : "/") + path;
}

void ApiClient::login_locked() {
    if (static_token_) {
        token_ = static_token_;
        return;
    }
    if (!username_ || username_->empty())
        throw ApiError("no AIBOX_WORKER_TOKEN and no AI_WORKER_USERNAME/AI_WORKER_PASSWORD configured");
    std::string body = json{{"username", *username_}, {"password", password_.value_or("")}}.dump();
    HttpResponse r;
    try {
        r = http_request("POST", url("/api/v1/auth/login"), &body, {"Content-Type: application/json"}, timeout_s_);
    } catch (const ApiError& e) {
        throw ApiError(std::string("login failed: ") + e.what());
    }
    if (r.status >= 400) throw ApiError("login failed: HTTP " + std::to_string(r.status), r.status, r.body.substr(0, 500));
    json j = json::parse(r.body, nullptr, false);
    if (j.is_discarded()) throw ApiError("login succeeded but access_token is missing");
    json b = unwrap(j);
    json tok;
    if (b.is_object()) tok = py_or(get_or_null(b, "access_token"), get_or_null(b, "accessToken"));
    if (!py_truthy(tok)) throw ApiError("login succeeded but access_token is missing");
    token_ = py_str(tok);
}

json ApiClient::request(const std::string& method, const std::string& path, const json* body) {
    std::string token;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (!token_ || token_->empty()) login_locked();
        token = token_.value_or("");
    }
    std::string data = body ? dumps(*body) : std::string();
    for (int attempt = 0; attempt < 2; ++attempt) {
        std::vector<std::string> headers = {"Authorization: Bearer " + token};
        if (body) headers.push_back("Content-Type: application/json");
        HttpResponse r;
        try {
            r = http_request(method, url(path), body ? &data : nullptr, headers, timeout_s_);
        } catch (const ApiError& e) {
            throw ApiError(e.what());
        }
        if (r.status == 401 && attempt == 0 && !static_token_) {
            std::lock_guard<std::recursive_mutex> lk(mu_);
            login_locked();
            token = token_.value_or("");
            continue;
        }
        if (r.status >= 400)
            throw ApiError(method + " " + path + ": HTTP " + std::to_string(r.status), r.status, r.body.substr(0, 500));
        if (r.body.empty()) return json::object();
        json j = json::parse(r.body, nullptr, false);
        if (j.is_discarded()) return json::object();
        return unwrap(j);
    }
    return json::object();
}

json ApiClient::get_config() {
    json cfg = request("GET", "/api/v1/runtime/config");
    if (!cfg.is_object()) throw ApiError("runtime/config: expected an object");
    return cfg;
}

void ApiClient::post_status(const json& status) { request("POST", "/api/v1/runtime/status", &status); }

json ApiClient::post_event(const json& payload) { return request("POST", "/api/v1/events", &payload); }

json ApiClient::post_counters(const json& items) {
    json body = {{"items", items}};
    return request("POST", "/api/v1/runtime/counters", &body);
}

json ApiClient::post_attendance(const json& items) {
    json body = {{"items", items}};
    return request("POST", "/api/v1/runtime/attendance", &body);
}

std::vector<json> ApiClient::pending_faces() {
    json items = request("GET", "/api/v1/runtime/pending-faces");
    if (items.is_object()) {
        json v = py_or(get_or_null(items, "items"), get_or_null(items, "faces"));
        items = py_truthy(v) ? v : json::array();
    }
    std::vector<json> out;
    if (items.is_array())
        for (const json& i : items)
            if (i.is_object()) out.push_back(i);
    return out;
}

json ApiClient::post_face_embeddings(const json& items) {
    json body = {{"items", items}};
    return request("POST", "/api/v1/runtime/face-embeddings", &body);
}

json ApiClient::post_track_shot(const json& item) { return request("POST", "/api/v1/runtime/nx/track-shots", &item); }

std::string ApiClient::get_bytes(const std::string& path_or_url) {
    std::string token;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        if (!token_ || token_->empty()) login_locked();
        token = token_.value_or("");
    }
    HttpResponse r;
    try {
        r = http_request("GET", url(path_or_url), nullptr, {"Authorization: Bearer " + token}, timeout_s_);
    } catch (const ApiError& e) {
        throw ApiError(std::string("GET ") + path_or_url + ": " + e.what());
    }
    if (r.status >= 400) throw ApiError("GET " + path_or_url + ": HTTP " + std::to_string(r.status), r.status);
    return r.body;
}

}  // namespace aibox
