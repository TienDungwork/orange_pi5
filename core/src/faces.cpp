#include "faces.hpp"

namespace aibox {

static const char* LOGN = "aibox.faces";

static bool provides_any(const json& m, std::initializer_list<const char*> caps) {
    json p = get_or_null(m, "provides");
    if (!p.is_array()) return false;
    for (const json& x : p)
        for (const char* c : caps)
            if (x.is_string() && x.get<std::string>() == c) return true;
    return false;
}

std::vector<json> embedding_models(const std::vector<json>& models) {
    std::vector<json> out;
    for (const json& m : models) {
        json t = get_or_null(m, "type");
        if ((t.is_string() && t.get<std::string>() == "embedding") || provides_any(m, {"face:embed"})) out.push_back(m);
    }
    return out;
}

std::vector<json> face_pipeline_models(const std::vector<json>& models) {
    std::vector<json> out;
    for (const json& m : models)
        if (provides_any(m, {"face:detect", "face:embed"})) out.push_back(m);
    return out;
}

FaceEnroller::FaceEnroller(IApi& api, IEngine& engine, std::string snap_dir, double timeout_s)
    : api_(api), engine_(engine), snap_dir_(std::move(snap_dir)), timeout_s_(timeout_s) {}

std::optional<std::string> FaceEnroller::image(const json& item) {
    json ip = get_or_null(item, "image_path");
    if (py_truthy(ip) && file_exists(py_str(ip))) {
        std::string data;
        if (read_file(py_str(ip), data)) return data;
        throw std::runtime_error("cannot read " + py_str(ip));
    }
    json b64 = get_or_null(item, "image_base64");
    if (py_truthy(b64)) return b64decode(py_str(b64));
    json url = py_or(get_or_null(item, "image_url"), get_or_null(item, "url"));
    if (py_truthy(url)) return api_.get_bytes(py_str(url));
    return std::nullopt;
}

int FaceEnroller::run_once(const std::string& model_id) {
    auto items = api_.pending_faces();
    if (items.empty()) return 0;
    make_dirs(snap_dir_);
    json results = json::array();
    size_t n = std::min(items.size(), static_cast<size_t>(batch));
    for (size_t i = 0; i < n; ++i) {
        const json& item = items[i];
        json fid = get_or_null(item, "id");
        std::string path = snap_dir_ + "/face-" + py_str(fid) + ".jpg";
        bool stop = false;
        try {
            auto data = image(item);
            if (!data || data->empty()) {
                results.push_back({{"face_id", fid}, {"status", "error"}, {"embedding", nullptr}, {"error", "image not available"}});
            } else {
                if (!write_file(path, *data)) throw std::runtime_error("cannot write " + path);
                auto res = engine_.request(
                    {{"cmd", "embed"}, {"req", "face-" + py_str(fid)}, {"path", path}, {"model", model_id}}, timeout_s_);
                const EmbedResult* er = res ? std::get_if<EmbedResult>(&*res) : nullptr;
                if (!er) {
                    LOGW(LOGN, "face %s: no embed reply from engine (retry next round)", py_str(fid).c_str());
                    stop = true;  // engine busy or without embed support: do not block on every photo
                } else if (er->ok && er->vec && !er->vec->empty()) {
                    results.push_back({{"face_id", fid}, {"status", "ok"}, {"embedding", *er->vec}, {"error", nullptr}});
                } else {
                    std::string err = er->error.value_or("");
                    results.push_back({{"face_id", fid},
                                       {"embedding", nullptr},
                                       {"error", er->error ? json(*er->error) : json()},
                                       {"status", (err.empty() || err == "no_face") ? "no_face" : "error"}});
                }
            }
        } catch (const std::exception& e) {
            LOGW(LOGN, "face %s: %s", py_str(fid).c_str(), e.what());
        }
        unlink_quiet(path);
        if (stop) break;
    }
    if (!results.empty()) {
        api_.post_face_embeddings(results);
        done += static_cast<int>(results.size());
        LOGI(LOGN, "posted %zu face embeddings", results.size());
    }
    return static_cast<int>(results.size());
}

}  // namespace aibox
