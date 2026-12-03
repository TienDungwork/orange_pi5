#include "capabilities.hpp"

#include <algorithm>
#include <tuple>

#include "rules/registry.hpp"

namespace aibox {

std::vector<std::string> CameraPlan::model_ids() const {
    std::vector<std::string> out = models;
    out.insert(out.end(), lowfps_models.begin(), lowfps_models.end());
    out.insert(out.end(), crop_models.begin(), crop_models.end());
    return out;
}

json CameraPlan::model_fps_json() const {
    json out = json::object();
    for (const auto& [k, v] : model_fps) out[k] = v;
    return out;
}

json CameraPlan::classes_json() const {
    json out = json::object();
    for (const auto& [k, v] : classes) out[k] = v;
    return out;
}

static std::string mid(const json& m) { return py_str(get_or_null(m, "id")); }

static std::set<std::string> provides(const json& m) {
    std::set<std::string> out;
    json p = get_or_null(m, "provides");
    if (py_truthy(p) && p.is_array())
        for (const json& x : p) out.insert(py_str(x));
    return out;
}

static double cost(const json& m) {
    json c = get_or_null(m, "cost_ms");
    if (!py_truthy(c)) return 0.0;
    return py_float(c).value_or(0.0);
}

std::vector<std::string> resolve_alternatives(const std::vector<std::string>& caps, const std::vector<json>& models,
                                              const std::set<std::string>& bad) {
    std::set<std::string> have;
    for (const json& m : models)
        if (!bad.count(mid(m))) {
            auto p = provides(m);
            have.insert(p.begin(), p.end());
        }
    std::vector<std::string> out;
    for (std::string c : caps) {
        if (c.find('|') != std::string::npos) {
            std::vector<std::string> alts;
            size_t i = 0;
            for (;;) {
                size_t j = c.find('|', i);
                std::string a = strip(c.substr(i, j == std::string::npos ? std::string::npos : j - i));
                if (!a.empty()) alts.push_back(a);
                if (j == std::string::npos) break;
                i = j + 1;
            }
            std::string pick = alts.empty() ? c : alts[0];
            for (const auto& a : alts)
                if (have.count(a)) {
                    pick = a;
                    break;
                }
            c = pick;
        }
        if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
    }
    return out;
}

std::pair<std::vector<json>, std::set<std::string>> select_models(const std::vector<std::string>& needed,
                                                                  const std::vector<json>& models,
                                                                  const std::set<std::string>& bad) {
    std::vector<const json*> pool;
    std::map<std::string, const json*> by_id;
    for (const json& m : models)
        if (!bad.count(mid(m))) {
            pool.push_back(&m);
            by_id[mid(m)] = &m;
        }
    std::set<std::string> uncovered(needed.begin(), needed.end());
    std::vector<const json*> selected;
    std::set<std::string> sel_ids;

    auto add = [&](const json* m) {
        std::string id = mid(*m);
        if (sel_ids.count(id)) return;
        selected.push_back(m);
        sel_ids.insert(id);
        for (const auto& p : provides(*m)) uncovered.erase(p);
    };
    auto best_for = [&](const std::set<std::string>& caps) -> const json* {
        const json* best = nullptr;
        std::tuple<size_t, bool, double, long> best_key{};
        for (const json* m : pool) {
            if (sel_ids.count(mid(*m))) continue;
            auto p = provides(*m);
            size_t inter = 0, extra = 0;
            for (const auto& x : p) (caps.count(x) ? inter : extra)++;
            if (!inter) continue;
            const json* st = get(*m, "stage");
            bool frame = st ? (st->is_string() && st->get<std::string>() == "frame") : true;
            // most capabilities covered, then frame stage, then cheapest, then fewest extras (max: first wins ties)
            std::tuple<size_t, bool, double, long> key{inter, frame, -cost(*m), -static_cast<long>(extra)};
            if (!best || key > best_key) {
                best = m;
                best_key = key;
            }
        }
        return best;
    };

    while (!uncovered.empty()) {
        const json* m = best_for(uncovered);
        if (!m) break;
        add(m);
    }
    // dependencies: after -> the producing model; crop_of -> a detector of those classes
    bool changed = true;
    while (changed) {
        changed = false;
        std::vector<const json*> snapshot = selected;
        for (const json* m : snapshot) {
            json dep = get_or_null(*m, "after");
            if (py_truthy(dep)) {
                std::string d = py_str(dep);
                if (!sel_ids.count(d) && by_id.count(d)) {
                    add(by_id[d]);
                    changed = true;
                }
            }
            std::set<std::string> parents;
            json co = get_or_null(*m, "crop_of");
            if (py_truthy(co) && co.is_array())
                for (const json& c : co) parents.insert("detect:" + py_str(c));
            std::set<std::string> have;
            for (const json* x : selected) {
                auto p = provides(*x);
                have.insert(p.begin(), p.end());
            }
            bool any = false;
            for (const auto& p : parents) any = any || have.count(p);
            if (!parents.empty() && !any) {
                const json* p = best_for(parents);
                if (p) {
                    add(p);
                    changed = true;
                }
            }
        }
    }
    std::vector<json> out;
    for (const json* m : selected) out.push_back(*m);
    return {out, uncovered};
}

std::vector<std::string> crop_order(const std::vector<json>& crops) {
    std::vector<std::string> ids;
    std::map<std::string, std::string> after;
    for (const json& m : crops) {
        ids.push_back(mid(m));
        json a = get_or_null(m, "after");
        if (py_truthy(a)) after[mid(m)] = py_str(a);
    }
    std::vector<std::string> out;
    std::function<void(const std::string&, int)> visit = [&](const std::string& i, int depth) {
        if (std::find(out.begin(), out.end(), i) != out.end() || depth > 10) return;
        auto it = after.find(i);
        if (it != after.end() && std::find(ids.begin(), ids.end(), it->second) != ids.end()) visit(it->second, depth + 1);
        out.push_back(i);
    };
    for (const auto& i : ids) visit(i, 0);
    return out;
}

// detect:<class> a model provides -> the classes it is used for. A model with more output channels than provided
// classes (coco6_det: 6 COCO channels, provides detect:person only) outputs / tracks only the provided ones; a model
// providing no detect:* capability keeps all of its classes. Channel order (and duplicates, head_det) is kept.
std::vector<std::string> usable_classes(const json& m) {
    std::vector<std::string> all, out;
    json cl = get_or_null(m, "classes");
    if (py_truthy(cl) && cl.is_array())
        for (const json& c : cl) all.push_back(py_str(c));
    auto prov = provides(m);
    bool any_detect = false;
    for (const auto& p : prov) any_detect = any_detect || starts_with(p, "detect:");
    if (!any_detect) return all;
    for (const auto& c : all)
        if (prov.count("detect:" + c)) out.push_back(c);
    return out;
}

static double num_or(const json& m, const char* key, double def) {
    json v = get_or_null(m, key);
    if (!py_truthy(v)) return def;
    auto f = py_float(v);
    return f && *f > 0 ? *f : def;
}

CameraPlan plan_camera(const json& camera, const std::vector<json>& rules, const std::vector<json>& models,
                       const std::set<std::string>& unavailable, double src_fps) {
    CameraPlan plan;
    plan.camera_id = py_str(get_or_null(camera, "id"));
    std::vector<std::string> needed;
    std::vector<double> confs;
    std::vector<std::vector<std::string>> rule_caps;  // resolved requirements per rule (fps routing)
    for (const json& r : rules) {
        auto req = rule_requires(r);
        for (const auto& cap : req)
            if (std::find(needed.begin(), needed.end(), cap) == needed.end()) needed.push_back(cap);
        rule_caps.push_back(resolve_alternatives(req, models, unavailable));
        json cfgv = get_or_null(r, "config");
        json cfg = cfgv.is_object() ? cfgv : json::object();
        const RuleTypeInfo* info = rule_type(py_str(get_or_null(r, "type")));
        double def = info ? info->default_confidence : 0.5;
        const json* c = get(cfg, "confidence");
        confs.push_back(c ? py_float(*c).value_or(def) : def);
    }
    needed = resolve_alternatives(needed, models, unavailable);
    plan.needed = needed;
    std::vector<std::string> optional;
    for (const json& r : rules)
        for (const auto& c : rule_optional(r))
            if (std::find(needed.begin(), needed.end(), c) == needed.end()) optional.push_back(c);
    std::vector<std::string> all = needed;
    all.insert(all.end(), optional.begin(), optional.end());
    auto [selected, missing] = select_models(all, models, unavailable);
    for (const auto& o : optional) missing.erase(o);  // optional capabilities without a model are simply not used
    plan.missing.assign(missing.begin(), missing.end());
    for (size_t i = 0; i < rules.size(); ++i) {
        std::vector<std::string> miss;
        for (const auto& c : rule_caps[i])
            if (missing.count(c)) miss.push_back(c);
        if (!miss.empty()) plan.rules_missing[py_str(get_or_null(rules[i], "id"))] = miss;
    }
    std::set<std::string> det_classes;
    for (const auto& c : needed)
        if (starts_with(c, "detect:")) det_classes.insert(c.substr(7));
    for (const json& m : selected) {
        std::set<std::string> parents;
        json co = get_or_null(m, "crop_of");
        if (py_truthy(co) && co.is_array())
            for (const json& c : co) parents.insert(py_str(c));
        bool any = false;
        for (const auto& p : parents) any = any || det_classes.count(p);
        if (!parents.empty() && !any) det_classes.insert(parents.begin(), parents.end());
    }
    std::vector<json> crops;
    const double cam_cap = num_or(camera, "fps", 0.0);
    for (const json& m : selected) {
        std::string id = mid(m);
        json st = get_or_null(m, "stage");
        std::string stage = py_truthy(st) ? py_str(st) : "frame";
        if (stage == "crop") {
            crops.push_back(m);
            continue;
        }
        (stage == "lowfps" ? plan.lowfps_models : plan.models).push_back(id);
        std::vector<std::string> mcls = usable_classes(m), wanted;
        for (const auto& c : mcls)
            if (det_classes.count(c)) wanted.push_back(c);
        plan.classes[id] = wanted.empty() ? mcls : wanted;

        // Per-model rate. The rules using this detector (one of its capabilities; a detector pulled in only as a crop
        // parent serves every rule) ask for their config fps; unset = "theo camera" = as fast as the model allows.
        // Caps: the model's fps_max (lowfps: its fps; neither: the rule types' cap, else AUTO_FPS_MAX_MODEL), the
        // camera fps and the source rate.
        auto prov = provides(m);
        std::vector<size_t> users;
        for (size_t i = 0; i < rules.size(); ++i)
            for (const auto& c : rule_caps[i])
                if (prov.count(c)) {
                    users.push_back(i);
                    break;
                }
        if (users.empty())
            for (size_t i = 0; i < rules.size(); ++i) users.push_back(i);
        double cap = num_or(m, "fps_max", 0.0);
        if (cap <= 0 && stage == "lowfps") cap = num_or(m, "fps", 2.0);
        if (cap <= 0) {
            cap = AUTO_FPS_MAX_MODEL;
            for (size_t i : users) {
                const RuleTypeInfo* ti = rule_type(py_str(get_or_null(rules[i], "type")));
                if (ti && ti->auto_fps_max && *ti->auto_fps_max > 0) cap = std::min(cap, *ti->auto_fps_max);
            }
        }
        double want = 0.0;  // highest explicit rate; any user without one follows the camera (the cap)
        bool follow = users.empty();
        for (size_t i : users) {
            json cfgv = get_or_null(rules[i], "config");
            double f = cfgv.is_object() ? num_or(cfgv, "fps", 0.0) : 0.0;
            if (f > 0) want = std::max(want, f);
            else follow = true;
        }
        double rate = follow ? cap : std::min(cap, want);
        if (cam_cap > 0) rate = std::min(rate, cam_cap);
        if (src_fps > 0) rate = std::min(rate, src_fps);
        plan.model_fps[id] = py_round(rate, 3);
    }
    plan.crop_models = crop_order(crops);
    plan.conf = confs.empty() ? 0.5 : py_round(std::max(0.05, *std::min_element(confs.begin(), confs.end())), 3);
    // the camera decodes at the highest rate one of its detectors runs at; each detector takes its share (engine)
    double fps = 0.0;
    for (const auto& kv : plan.model_fps) fps = std::max(fps, kv.second);
    plan.fps = fps;
    return plan;
}

json model_command(const json& m, const std::string& models_dir) {
    json files = json::object();
    json f = get_or_null(m, "files");
    std::string base = models_dir;
    while (!base.empty() && base.back() == '/') base.pop_back();
    if (py_truthy(f) && f.is_object())
        for (auto it = f.begin(); it != f.end(); ++it) {
            std::string p = py_str(it.value());
            files[it.key()] = starts_with(p, "/") ? p : base + "/" + p;
        }
    json st = get_or_null(m, "stage");
    json cmd = {{"cmd", "model"},
                {"id", mid(m)},
                {"type", get_or_null(m, "type")},
                {"stage", py_truthy(st) ? st : json("frame")},
                {"files", files}};
    // runtime: npu (default) | cpu (engine cpu_model.hpp, ONNX on the CPU); threads: its intra-op threads
    for (const char* k : {"input", "output", "classes", "class_quality", "crop_of", "after", "fps", "runtime", "threads"}) {
        const json* v = get(m, k);
        if (v && !v->is_null()) cmd[k] = *v;
    }
    return cmd;
}

}  // namespace aibox
