#include "model.hpp"

#include <algorithm>

namespace aibox {

static std::string as_str(const json& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_number_integer()) return std::to_string(v.get<long long>());
    return v.dump();
}

static std::vector<std::string> str_list(const json& j, const char* key) {
    std::vector<std::string> r;
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return r;
    if (it->is_string()) { r.push_back(it->get<std::string>()); return r; }
    if (it->is_array()) for (auto& v : *it) r.push_back(as_str(v));
    return r;
}

bool ModelSpec::parse(const json& j, ModelSpec& s, std::string& err) {
    s = ModelSpec{};
    s.id = as_str(j.value("id", json("")));
    if (s.id.empty()) { err = "model without id"; return false; }
    s.type = j.value("type", std::string());
    s.stage = j.value("stage", std::string("frame"));
    if (s.type.empty()) { err = "model " + s.id + " without type"; return false; }
    if (s.stage != "frame" && s.stage != "crop" && s.stage != "lowfps") { err = "bad stage " + s.stage; return false; }
    auto f = j.find("files");
    if (f != j.end() && f->is_object()) {
        for (auto& [k, v] : f->items()) {
            int b = 0;
            try { b = std::stoi(k); } catch (...) { err = "bad batch key " + k; return false; }
            if (b <= 0 || !v.is_string()) { err = "bad files entry " + k; return false; }
            s.files[b] = v.get<std::string>();
        }
    } else if (f != j.end() && f->is_string()) {
        s.files[1] = f->get<std::string>();
    }
    if (s.type == "face_det") s.in_w = s.in_h = 320;
    if (s.type == "embedding") s.in_w = s.in_h = 112;
    if (s.type == "plate_det") s.in_w = s.in_h = 512;
    if (s.type == "plate_kpt") s.in_w = s.in_h = 320;
    if (s.type == "plate_ocr") s.in_w = s.in_h = 256;
    if (s.type == "vehicle_attr") s.in_w = s.in_h = 240;
    if (s.type == "plate_det" || s.type == "plate_kpt" || s.type == "plate_ocr" || s.type == "vehicle_attr") {
        s.mean = 0.f;  // pixel/255
        s.std = 255.f;
    }
    auto in = j.find("input");
    if (in != j.end() && in->is_object()) {
        auto num = [&](const char* k, double d) {
            auto it = in->find(k);
            return (it != in->end() && it->is_number()) ? it->get<double>() : d;
        };
        s.in_w = int(num("width", s.in_w));
        s.in_h = int(num("height", s.in_h));
        s.mean = float(num("mean", s.mean));
        s.std = float(num("std", s.std));
        auto lay = in->find("layout");
        if (lay != in->end() && lay->is_string()) s.layout = lay->get<std::string>();
    }
    if (!s.layout.empty() && s.layout != "NHWC" && s.layout != "NCHW") { err = "bad layout " + s.layout; return false; }
    if (s.std == 0) { err = "input std must not be 0"; return false; }
    if (s.in_w <= 0 || s.in_h <= 0) {
        err = "bad input size " + std::to_string(s.in_w) + "x" + std::to_string(s.in_h);
        return false;
    }
    auto out = j.find("output");
    if (out != j.end() && out->is_object()) {
        auto f = out->find("format");
        if (f != out->end() && f->is_string()) s.out_format = f->get<std::string>();
        auto d = out->find("dim");
        if (d != out->end() && d->is_number_integer()) s.dim = std::max(0, d->get<int>());
    }
    s.classes = str_list(j, "classes");
    s.quality = str_list(j, "class_quality");
    if (!s.quality.empty() && s.quality.size() != s.classes.size()) { err = "class_quality must match classes"; return false; }
    s.crop_of = str_list(j, "crop_of");
    auto a = j.find("after");
    if (a != j.end() && !a->is_null()) s.after = as_str(*a);
    auto fps = j.find("fps");
    if (fps != j.end() && fps->is_number() && fps->get<double>() > 0) s.fps = fps->get<double>();
    auto rt = j.find("runtime");
    if (rt != j.end() && rt->is_string() && !rt->get<std::string>().empty()) s.runtime = rt->get<std::string>();
    if (s.runtime != "npu" && s.runtime != "cpu") { err = "bad runtime " + s.runtime + " (npu | cpu)"; return false; }
    if (s.runtime == "cpu" && s.stage != "crop") { err = "runtime cpu is for crop-stage models only"; return false; }
    auto th = j.find("threads");
    if (th != j.end() && th->is_number_integer()) s.threads = std::clamp(th->get<int>(), 0, 8);
    return true;
}

}  // namespace aibox
