#include "npu_history.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace aibox {

void NpuHistory::add(double now_s, const std::map<std::string, std::pair<double, bool>>& sample,
                     const std::map<std::string, std::string>& sigs) {
    const long long minute = static_cast<long long>(std::floor(now_s / 60.0));
    for (const auto& [cam, sig] : sigs) {
        Cam& c = cams_[cam];
        if (c.sig != sig) c = Cam{sig, {}, -1, 0, 0, true};  // new plan: its own history
        if (c.minute != minute) {
            // a minute of at least 3 stat lines, all with frames, becomes a sample
            if (c.minute >= 0 && c.ok && c.n >= 3) {
                c.samples.push_back(c.sum / c.n);
                while (static_cast<int>(c.samples.size()) > window_min_) c.samples.pop_front();
            }
            c.minute = minute;
            c.sum = 0;
            c.n = 0;
            c.ok = true;
        }
        auto it = sample.find(cam);
        if (it == sample.end() || !it->second.second) {
            c.ok = false;
            continue;
        }
        c.sum += it->second.first;
        ++c.n;
    }
    for (auto it = cams_.begin(); it != cams_.end();)  // cameras gone from the config
        it = sigs.count(it->first) ? std::next(it) : cams_.erase(it);
}

std::optional<json> NpuHistory::report(const std::string& cam, const std::string& sig) const {
    auto it = cams_.find(cam);
    if (it == cams_.end() || it->second.sig != sig || it->second.samples.empty()) return std::nullopt;
    std::vector<double> v(it->second.samples.begin(), it->second.samples.end());
    std::sort(v.begin(), v.end());
    const size_t k = static_cast<size_t>(std::ceil(0.95 * static_cast<double>(v.size()))) - 1;
    double mean = 0;
    for (double x : v) mean += x;
    mean /= static_cast<double>(v.size());
    auto r1 = [](double x) { return std::round(x * 10) / 10; };
    return json{{"p95_ms", r1(v[std::min(k, v.size() - 1)])}, {"mean_ms", r1(mean)},
                {"minutes", static_cast<int>(v.size())}, {"window_minutes", window_min_}};
}

json NpuHistory::to_json() const {
    json out = json::object();
    for (const auto& [cam, c] : cams_) {
        json s = json::array();
        for (double x : c.samples) s.push_back(std::round(x * 100) / 100);
        out[cam] = {{"sig", c.sig}, {"samples", s}};
    }
    return out;
}

void NpuHistory::from_json(const json& j) {
    cams_.clear();
    if (!j.is_object()) return;
    for (auto it = j.begin(); it != j.end(); ++it) {
        if (!it.value().is_object()) continue;
        Cam c;
        c.sig = it.value().value("sig", "");
        const json& s = it.value().contains("samples") ? it.value()["samples"] : json::array();
        if (s.is_array())
            for (const json& x : s)
                if (x.is_number()) c.samples.push_back(x.get<double>());
        while (static_cast<int>(c.samples.size()) > window_min_) c.samples.pop_front();
        cams_[it.key()] = std::move(c);
    }
}

}  // namespace aibox
