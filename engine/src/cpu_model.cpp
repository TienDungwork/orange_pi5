// CPU model runtime (see cpu_model.hpp).
#include "cpu_model.hpp"

#include <algorithm>
#include <cstring>

#include "common.hpp"
#include "crop.hpp"
#include "image.hpp"
#include "models/model.hpp"

#ifdef AIBOX_HAVE_ORT
#include <onnxruntime_cxx_api.h>
#include <onnxruntime_session_options_config_keys.h>
#endif

namespace aibox {

#ifdef AIBOX_HAVE_ORT
struct CpuModel::Impl {
    Ort::Session session{nullptr};
    Ort::MemoryInfo mem{nullptr};
    std::string in_name;
    std::vector<int64_t> in_shape;  // [1, h, w, 3] or [1, 3, h, w]
};

// One process-wide ONNX Runtime environment (created with the first CPU model, lives until exit).
static Ort::Env& ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "aibox-engine");
    return env;
}
#else
struct CpuModel::Impl {};
#endif

CpuModel::CpuModel() = default;
CpuModel::~CpuModel() { shutdown(); }

std::shared_ptr<CpuModel> CpuModel::load(const std::string& file, const ModelSpec& s, int threads, int queue,
                                         std::string& err) {
#ifndef AIBOX_HAVE_ORT
    (void)file; (void)s; (void)threads; (void)queue;
    err = "cpu runtime unavailable (aibox-engine built without ONNX Runtime)";
    return nullptr;
#else
    std::shared_ptr<CpuModel> m(new CpuModel());
    m->impl_ = std::make_unique<Impl>();
    m->in_w_ = s.in_w;
    m->in_h_ = s.in_h;
    m->nchw_ = s.layout == "NCHW";
    m->mean_ = s.mean;
    m->std_ = s.std;
    m->queue_max_ = std::max(1, queue);
    try {
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(std::max(1, threads));
        so.SetInterOpNumThreads(1);
        so.SetExecutionMode(ORT_SEQUENTIAL);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        // idle intra-op threads sleep instead of spinning: the worker runs a few crops per second, not a stream
        so.AddConfigEntry(kOrtSessionOptionsConfigAllowIntraOpSpinning, "0");
        m->impl_->session = Ort::Session(ort_env(), file.c_str(), so);
        Ort::Session& ss = m->impl_->session;
        Ort::AllocatorWithDefaultOptions alloc;
        if (ss.GetInputCount() != 1) { err = file + ": expected 1 input, got " + std::to_string(ss.GetInputCount()); return nullptr; }
        m->impl_->in_name = ss.GetInputNameAllocated(0, alloc).get();
        {
            Ort::TypeInfo ti = ss.GetInputTypeInfo(0);
            if (ti.GetONNXType() != ONNX_TYPE_TENSOR) { err = file + ": input is not a tensor"; return nullptr; }
            auto tsi = ti.GetTensorTypeAndShapeInfo();
            if (tsi.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) { err = file + ": input is not float32"; return nullptr; }
            std::vector<int64_t> shape = tsi.GetShape();
            const std::vector<int64_t> want = m->nchw_ ? std::vector<int64_t>{1, 3, s.in_h, s.in_w}
                                                       : std::vector<int64_t>{1, s.in_h, s.in_w, 3};
            bool ok = shape.size() == 4;
            for (size_t k = 0; ok && k < 4; ++k) ok = shape[k] < 0 || shape[k] == want[k];  // -1 = dynamic
            if (!ok) {
                std::string got;
                for (auto d : shape) got += (got.empty() ? "" : "x") + std::to_string(d);
                err = file + ": input " + m->impl_->in_name + " is [" + got + "], expected " +
                      (m->nchw_ ? "[1x3x" : "[1x") + std::to_string(s.in_h) + "x" + std::to_string(s.in_w) +
                      (m->nchw_ ? "]" : "x3]");
                return nullptr;
            }
            m->impl_->in_shape = want;
        }
        const size_t no = ss.GetOutputCount();
        for (size_t k = 0; k < no; ++k) {
            m->out_names_.push_back(ss.GetOutputNameAllocated(k, alloc).get());
            Ort::TypeInfo ti = ss.GetOutputTypeInfo(k);
            if (ti.GetONNXType() != ONNX_TYPE_TENSOR) { err = file + ": output " + m->out_names_.back() + " is not a tensor"; return nullptr; }
            auto tsi = ti.GetTensorTypeAndShapeInfo();
            if (tsi.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                err = file + ": output " + m->out_names_.back() + " is not float32";
                return nullptr;
            }
            size_t n = 1;
            for (auto d : tsi.GetShape()) n *= size_t(d > 0 ? d : 1);  // dynamic batch = 1
            m->out_sizes_.push_back(n);
        }
        m->impl_->mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    } catch (const std::exception& e) {
        err = file + ": " + e.what();
        return nullptr;
    }
    m->in_buf_.assign(size_t(s.in_w) * s.in_h * 3, 0.f);
    return m;
#endif
}

void CpuModel::start(Done done, Dropped on_drop) {
    std::lock_guard<std::mutex> lk(mu_);
    if (started_ || stop_) return;
    done_ = std::move(done);
    dropped_cb_ = std::move(on_drop);
    started_ = true;
    th_ = std::thread([this] { loop(); });
}

void CpuModel::shutdown() {
    std::deque<Job> left;
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        left.swap(q_);
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
    for (auto& j : left) {
        ++dropped;
        if (dropped_cb_) dropped_cb_(*j.item);
    }
}

size_t CpuModel::queued() {
    std::lock_guard<std::mutex> lk(mu_);
    return q_.size();
}

void CpuModel::push(std::shared_ptr<CropItem> item, bool retry) {
    std::shared_ptr<CropItem> victim;
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || !started_) {
            victim = std::move(item);
        } else {
            if (int(q_.size()) >= queue_max_) {
                // full: the oldest queued retry goes first (that track already has attributes); with none queued an
                // incoming retry is dropped itself, else the oldest first crop
                auto v = std::find_if(q_.begin(), q_.end(), [](const Job& j) { return j.retry; });
                if (v == q_.end() && retry) {
                    victim = std::move(item);
                } else {
                    if (v == q_.end()) v = q_.begin();
                    victim = std::move(v->item);
                    q_.erase(v);
                }
            }
            if (item) q_.push_back(Job{std::move(item), retry});
        }
    }
    if (victim) {
        ++dropped;
        if (dropped_cb_) dropped_cb_(*victim);
    }
    cv_.notify_one();
}

void CpuModel::loop() {
    std::vector<std::vector<float>> outs;
    for (;;) {
        Job j;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
            if (stop_) return;  // shutdown() drops what is left
            j = std::move(q_.front());
            q_.pop_front();
        }
        const double t0 = mono_ms();
        std::string err;
        const bool ok = infer(*j.item, outs, err);
        run_us += uint64_t(std::max(0.0, (mono_ms() - t0) * 1000.0));
        ++runs;
        if (!ok) {
            const uint64_t n = ++errors;
            if (n <= 5 || n % 100 == 0) logf("warn", "cpu model: %s (%llu errors)", err.c_str(), (unsigned long long)n);
            if (dropped_cb_) dropped_cb_(*j.item);
            continue;
        }
        ++out;
        if (done_) done_(*j.item, outs);
    }
}

bool CpuModel::infer(CropItem& it, std::vector<std::vector<float>>& outs, std::string& err) {
#ifndef AIBOX_HAVE_ORT
    (void)it; (void)outs;
    err = "cpu runtime unavailable";
    return false;
#else
    if (it.iw <= 0 || it.ih <= 0 || it.img.size() < size_t(it.iw) * it.ih * 3) { err = "empty crop"; return false; }
    // RGB bytes at the input size (the post worker already resized them: no copy then)
    std::vector<uint8_t> tmp;
    const uint8_t* rgb = it.img.data();
    if (it.iw != in_w_ || it.ih != in_h_) {
        tmp.resize(size_t(in_w_) * in_h_ * 3);
        resize_rgb(it.img.data(), it.iw, it.ih, tmp.data(), in_w_ * 3, in_w_, in_h_);
        rgb = tmp.data();
    }
    float lut[256];
    for (int v = 0; v < 256; ++v) lut[v] = (float(v) - mean_) / std_;
    const size_t hw = size_t(in_w_) * in_h_;
    float* d = in_buf_.data();
    if (nchw_) {
        for (size_t p = 0; p < hw; ++p)
            for (int c = 0; c < 3; ++c) d[size_t(c) * hw + p] = lut[rgb[p * 3 + size_t(c)]];
    } else {
        for (size_t k = 0; k < hw * 3; ++k) d[k] = lut[rgb[k]];
    }
    try {
        Impl& im = *impl_;
        Ort::Value in = Ort::Value::CreateTensor<float>(im.mem, in_buf_.data(), in_buf_.size(), im.in_shape.data(),
                                                        im.in_shape.size());
        const char* in_names[1] = {im.in_name.c_str()};
        std::vector<const char*> on;
        for (auto& n : out_names_) on.push_back(n.c_str());
        std::vector<Ort::Value> ov = im.session.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, on.data(), on.size());
        outs.resize(ov.size());
        for (size_t k = 0; k < ov.size(); ++k) {
            const size_t n = ov[k].GetTensorTypeAndShapeInfo().GetElementCount();
            const float* p = ov[k].GetTensorData<float>();
            outs[k].assign(p, p + n);
        }
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
#endif
}

}  // namespace aibox
