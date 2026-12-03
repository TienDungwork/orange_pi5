// Measured NPU cost per camera for the NPU budget. The engine's stat line (every 10 s) carries per_cam npu_ms (NPU
// ms/s of that camera, its share of the busy time). One sample per minute and camera: the mean of the stat lines of
// that minute, kept only when the camera processed frames in every one of them (a camera that is down measures
// nothing, which says nothing about its cost). A rolling window per camera (24 h), restarted when the camera's plan
// (models, model fps) changes: the history only describes the plan it was measured with. aiboxd reserves the p95 of a
// full window instead of the manifest estimate (catalog.ComputeBudget).
#pragma once

#include <deque>
#include <map>
#include <optional>
#include <string>

#include "util.hpp"

namespace aibox {

class NpuHistory {
public:
    explicit NpuHistory(int window_min = 1440) : window_min_(window_min) {}

    // one engine stat line at epoch second now_s: camera -> (npu_ms, processing frames); sigs: camera -> plan
    // signature (cameras missing from sigs are not running and are left as they are)
    void add(double now_s, const std::map<std::string, std::pair<double, bool>>& sample,
             const std::map<std::string, std::string>& sigs);
    // {"p95_ms", "mean_ms", "minutes", "window_minutes"} of a camera's current plan (nullopt: no sample yet)
    std::optional<json> report(const std::string& cam, const std::string& sig) const;

    json to_json() const;
    void from_json(const json& j);
    int window_min() const { return window_min_; }

private:
    struct Cam {
        std::string sig;
        std::deque<double> samples;  // one per complete minute, oldest first
        long long minute = -1;       // minute being collected (epoch minutes)
        double sum = 0;
        int n = 0;
        bool ok = true;              // every stat line of that minute processed frames
    };
    int window_min_;
    std::map<std::string, Cam> cams_;
};

}  // namespace aibox
