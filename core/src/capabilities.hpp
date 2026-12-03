// Capability resolution (port of runner/aibox_runner/capabilities.py): rules require capabilities, models provide
// them; per camera a greedy set cover picks the models, `after:` / `crop_of:` dependencies are pulled in.
// 2026-10-23 routing (docs/ARCHITECTURE.md §2.1): one detector per pipeline, each with its own rate per camera.
#pragma once

#include <map>
#include <set>
#include <string>
#include <vector>

#include "util.hpp"

namespace aibox {

struct CameraPlan {
    std::string camera_id;
    std::vector<std::string> models;         // stage frame
    std::vector<std::string> crop_models;    // stage crop, dependency order
    std::vector<std::string> lowfps_models;  // stage lowfps
    std::map<std::string, std::vector<std::string>> classes;
    // detector (frame / lowfps stage) -> frames per second it runs on this camera (engine "model_fps")
    std::map<std::string, double> model_fps;
    double conf = 0.5;
    double fps = 0.0;  // camera decode rate = the highest model_fps (0 = no detector)
    std::vector<std::string> needed;
    std::vector<std::string> missing;  // sorted
    std::map<std::string, std::vector<std::string>> rules_missing;

    std::vector<std::string> model_ids() const;
    json classes_json() const;
    json model_fps_json() const;
};

// a detector without fps_max (and without a rule type cap) runs at most this often per camera
constexpr double AUTO_FPS_MAX_MODEL = 25.0;

std::vector<std::string> resolve_alternatives(const std::vector<std::string>& caps, const std::vector<json>& models,
                                              const std::set<std::string>& unavailable = {});
// greedy set cover: (selected models, uncovered capabilities)
std::pair<std::vector<json>, std::set<std::string>> select_models(const std::vector<std::string>& needed,
                                                                  const std::vector<json>& models,
                                                                  const std::set<std::string>& unavailable = {});
std::vector<std::string> crop_order(const std::vector<json>& crops);
// src_fps: the stream's frame rate when known (0 = unknown): no detector is asked for more frames than that
CameraPlan plan_camera(const json& camera, const std::vector<json>& rules, const std::vector<json>& models,
                       const std::set<std::string>& unavailable = {}, double src_fps = 0.0);
// the classes of a detector that rules can use (its detect:<class> provides; all classes if it provides none)
std::vector<std::string> usable_classes(const json& m);
// manifest entry -> engine {"cmd":"model"} with absolute file paths
json model_command(const json& m, const std::string& models_dir);

}  // namespace aibox
