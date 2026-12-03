// The CIX P1 VPU (Linlon "mvx" V4L2 mem2mem driver) driven directly, without libavcodec's v4l2m2m wrapper.
// Why: the CIX libavcodec forces 12 frame + 8 bitstream buffers of 2 MB per decoder and 6 + 5 per encoder (~85 / ~45 MB
// a session), queues encoder pictures by user pointer and only moves data when the caller pushes; with 20 cameras
// decoding and encoding in one process decode fell to ~10 fps. Here every queue is MMAP with the driver's own
// minimum of buffers, the bitstream buffers are sized for the stream, and nothing blocks: the caller polls fd().
// No engine dependency (engine/tools/mvxbench.cpp builds with this file alone).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aibox::mvx {

// one V4L2 queue: MPLANE, MMAP; a buffer is one plane (bitstream, RGB) or two (the driver's NV12: Y, then UV)
struct Port {
    struct B { uint8_t* p[2] = {nullptr, nullptr}; size_t len[2] = {0, 0}; int n = 0; bool queued = false; };
    int fd = -1;
    uint32_t type = 0;
    std::vector<B> b;
    bool on = false;

    bool request(int n, std::string* err);
    void release();  // stream off, unmap, free the driver's buffers
    bool queue(int i, size_t used0, size_t used1, int64_t ts, uint32_t flags);
    // index of a finished buffer, -1 when none is ready, -2 on an error
    int dequeue(size_t& used, int64_t& ts, uint32_t& flags);  // used: bytes in the first plane
    bool stream(bool start);
    int free_index() const;
    int queued() const;
    size_t bytes() const;
};

// the VPU's V4L2 node by its driver name ("mvxdec" / "mvxenc"): the numbers change between boots (the camera ISP
// driver can take /dev/video0 first); falls back to `fallback` when not found
std::string find_node(const char* name, const char* fallback);

struct DecCfg {
    std::string dev;           // empty: find_node("mvxdec")
    bool hevc = false;
    int w = 1920, h = 1080;    // the stream's size (a hint: the VPU reports the real one)
    bool rgb = false;          // RGB24 pictures instead of NV12
    int out_w = 0, out_h = 0;  // > 0: the VPU scales the picture down to this size
    int in_bufs = 2;           // bitstream buffers
    size_t in_size = 768 << 10;
    int extra = 1;             // picture buffers above the VPU's minimum for the stream
    int reorder = -1;          // 0: pictures leave in decode order at once (streams without B-frames), -1: driver default
    int priority = -1;         // the driver's scheduler: 1 high, 2 normal (default), 3 low
    int job_frames = -1;       // pictures per VPU job (default 1)
};

struct DecFrame {
    int index = -1;
    const uint8_t* data = nullptr;  // NV12: the Y rows (`stride` bytes each); RGB: packed rows
    const uint8_t* uv = nullptr;    // NV12: the interleaved UV rows (h / 2 of them, `stride` bytes each)
    size_t used = 0;
    int w = 0, h = 0, stride = 0;
    int64_t pts = 0;
    uint32_t flags = 0;
};

class Decoder {
public:
    Decoder() = default;
    ~Decoder() { close(); }
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    bool open(const DecCfg& c, std::string* err);
    void close();
    int fd() const { return fd_; }
    // one access unit (Annex B). 0 = queued, 1 = no free bitstream buffer (wait(), recv(), then again), -1 = error
    int send(const uint8_t* d, size_t n, int64_t pts);
    // 1 = a picture (give it back with release()), 0 = none ready, -1 = error / end of stream
    int recv(DecFrame& f);
    void release(const DecFrame& f);
    // sleeps until a picture, a free bitstream buffer (want_in) or an event is ready; false on a timeout
    bool wait(int ms, bool want_in);

    int n_pictures() const { return int(cap_.b.size()); }
    size_t mapped_bytes() const { return in_.bytes() + cap_.bytes(); }
    int reconfigs() const { return reconfigs_; }
    const std::string& info() const { return info_; }

private:
    bool setup_capture(std::string* err);
    bool events();

    DecCfg c_;
    int fd_ = -1;
    Port in_, cap_;
    int w_ = 0, h_ = 0, stride_ = 0;
    int src_w_ = 0, src_h_ = 0;  // the stream's size once the VPU reported it (unscaled decoders); 0 = the DecCfg hint
    int reconfigs_ = 0;
    bool eos_ = false;
    std::string info_;
};

struct EncCfg {
    std::string dev;           // empty: find_node("mvxenc")
    int w = 1920, h = 1080;
    int fps = 15;
    int kbps = 4000;
    int gop = 30;              // pictures between IDRs
    int in_bufs = 0;           // picture buffers (0: the driver's minimum + 1)
    int out_bufs = 2;          // bitstream buffers
    size_t out_size = 768 << 10;
    int priority = -1;         // the driver's scheduler: 1 high, 2 normal (default), 3 low
    int job_frames = -1;       // pictures per VPU job (default 1)
};

struct EncPicture {  // an input buffer to fill: NV12, h rows of Y and h / 2 rows of UV, `stride` bytes each
    int index = -1;
    uint8_t* y = nullptr;
    uint8_t* uv = nullptr;
    int stride = 0;
};

struct EncPacket {
    int index = -1;
    const uint8_t* data = nullptr;
    size_t size = 0;
    int64_t pts = 0;
    bool key = false;
    uint32_t flags = 0;
};

class Encoder {
public:
    Encoder() = default;
    ~Encoder() { close(); }
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    bool open(const EncCfg& c, std::string* err);
    void close();
    int fd() const { return fd_; }
    // a free picture buffer to draw into; false when every one is still inside the VPU
    bool picture(EncPicture& p);
    // keeps a picture from picture() reserved (picture() will not hand it out again) until it is submitted: for
    // callers that fill several pictures and queue them together
    void hold(const EncPicture& p);
    bool submit(const EncPicture& p, int64_t pts, bool idr);
    // 1 = a packet (give it back with release()), 0 = none ready, -1 = error
    int recv(EncPacket& k);
    void release(const EncPacket& k);
    bool wait(int ms, bool want_in);

    size_t mapped_bytes() const { return in_.bytes() + cap_.bytes(); }
    const std::string& info() const { return info_; }

private:
    EncCfg c_;
    int fd_ = -1;
    Port in_, cap_;
    int stride_ = 0;
    size_t used_[2] = {0, 0};
    std::vector<char> held_;
    std::string info_;
};

}  // namespace aibox::mvx
