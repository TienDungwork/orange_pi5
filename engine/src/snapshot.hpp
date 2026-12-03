// {"cmd":"snap","id":..,"req":..}: encode the latest decoded frame of a camera to <snap_dir>/<req>.jpg on a
// background thread and answer {"t":"snap","req":..,"path":..,"ok":..}.
#pragma once

#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "camera.hpp"

namespace aibox {

// RGB24 -> JPEG file. Returns false and err on failure.
bool write_jpeg(const std::string& path, const uint8_t* rgb, int w, int h, int quality, std::string& err);
// NV12 (w % 16 == 0, h even) -> JPEG file without an RGB pass.
bool write_jpeg_nv12(const std::string& path, const uint8_t* nv12, int w, int h, int quality, std::string& err);
// RGB24 -> JPEG bytes in memory (face_emb head crops). Returns false on failure.
bool encode_jpeg(const uint8_t* rgb, int w, int h, int quality, std::string& out);

class Snapshotter {
public:
    explicit Snapshotter(const Options& o);
    ~Snapshotter();
    void request(std::shared_ptr<Camera> cam, const std::string& cam_id, const std::string& req);
    size_t queued() { std::lock_guard<std::mutex> g(mu_); return q_.size(); }

private:
    struct Req { std::shared_ptr<Camera> cam; std::string cam_id, req; };
    void loop();
    const Options& o_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Req> q_;
    bool stop_ = false;
    std::vector<std::thread> th_;  // kThreads encoders (RK3588: one MPP JPEG session each, 4 jpege cores)
};

}  // namespace aibox
