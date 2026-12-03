// RK3588 hardware JPEG encoder (MPP, the VEPU's jpege cores) for NV12 snapshots: a 2688x1520 frame takes
// ~56 ms of a big CPU core in libjpeg, ~13 ms here with a copy, less from a dma-buf. One encoder per thread (not
// thread safe); encode_* return false when the engine is built without librockchip_mpp or the encoder could not be
// opened (callers fall back to libjpeg).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace aibox {

class MppJpeg {
public:
    MppJpeg();
    ~MppJpeg();
    MppJpeg(const MppJpeg&) = delete;
    MppJpeg& operator=(const MppJpeg&) = delete;
    // NV12 (Y rows of w bytes, then interleaved UV) -> JPEG bytes. quality 1..99 (as libjpeg's).
    bool encode_nv12(const uint8_t* nv12, int w, int h, int quality, std::string& out, std::string& err);
    // the same from a dma-buf holding the NV12 frame (w, h multiples of 16): the encoder reads it, no copy
    bool encode_nv12_fd(int fd, size_t size, int w, int h, int quality, std::string& out, std::string& err);
    static bool built();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace aibox
