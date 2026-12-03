// Employee photo -> face embedding through the engine (port of runner/aibox_runner/faces.py).
//   GET /api/v1/runtime/pending-faces -> [{id, employee_id, image_url, image_path (same box), status}]
//   engine {"cmd":"embed","req":"face-<id>","path":"<snap_dir>/face-<id>.jpg","model":"<id>"} -> {"t":"embed",...}
//   POST /api/v1/runtime/face-embeddings {"items":[{face_id, status: ok|no_face|error, embedding, error}]}
#pragma once

#include <string>
#include <vector>

#include "api.hpp"
#include "engine.hpp"

namespace aibox {

std::vector<json> embedding_models(const std::vector<json>& models);
std::vector<json> face_pipeline_models(const std::vector<json>& models);

class FaceEnroller {
public:
    FaceEnroller(IApi& api, IEngine& engine, std::string snap_dir, double timeout_s = 5.0);
    // number of results posted (0 = nothing to do or not possible)
    int run_once(const std::string& model_id);
    int done = 0;
    int batch = 20;

private:
    std::optional<std::string> image(const json& item);
    IApi& api_;
    IEngine& engine_;
    std::string snap_dir_;
    double timeout_s_;
};

}  // namespace aibox
