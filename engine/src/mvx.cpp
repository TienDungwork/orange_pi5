#include "mvx.hpp"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace aibox::mvx {

namespace {

// mvx-v4l2-controls.h (CIX SDK): custom controls and buffer flags
constexpr uint32_t kCidBase = V4L2_CTRL_CLASS_CODEC + 0x2000;
constexpr uint32_t kCidNaluFormat = kCidBase + 1;       // 1 = start codes
constexpr uint32_t kCidFrameReordering = kCidBase + 7;
constexpr uint32_t kCidGopType = kCidBase + 10;         // 2 = low delay (I/P)
constexpr uint32_t kCidJobFrames = kCidBase + 0x49;     // pictures per job (the driver forces 0 / 1 with 1 / 2 sessions)
constexpr uint32_t kCidPriority = kCidBase + 0x4c;      // order among the sessions waiting for one of the 4 LSIDs
constexpr uint32_t kFlagNeedRealloc = 0x20000000;

int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do r = ::ioctl(fd, req, arg);
    while (r < 0 && errno == EINTR);
    return r;
}

std::string errstr(const char* what) { return std::string(what) + ": " + std::strerror(errno); }

bool set_ctrl(int fd, uint32_t id, int32_t v) {
    v4l2_control c{};
    c.id = id;
    c.value = v;
    return xioctl(fd, VIDIOC_S_CTRL, &c) == 0;
}

int get_ctrl(int fd, uint32_t id, int def) {
    v4l2_control c{};
    c.id = id;
    return xioctl(fd, VIDIOC_G_CTRL, &c) == 0 ? c.value : def;
}

bool set_fmt(int fd, uint32_t type, uint32_t fourcc, int w, int h, size_t sizeimage, v4l2_format* out) {
    v4l2_format f{};
    f.type = type;
    f.fmt.pix_mp.pixelformat = fourcc;
    f.fmt.pix_mp.width = uint32_t(w);
    f.fmt.pix_mp.height = uint32_t(h);
    f.fmt.pix_mp.num_planes = sizeimage ? 1 : 2;
    f.fmt.pix_mp.field = V4L2_FIELD_NONE;
    f.fmt.pix_mp.plane_fmt[0].sizeimage = uint32_t(sizeimage);
    if (xioctl(fd, VIDIOC_S_FMT, &f) < 0) return false;
    if (out) *out = f;
    return true;
}

bool subscribe(int fd, uint32_t type) {
    v4l2_event_subscription s{};
    s.type = type;
    return xioctl(fd, VIDIOC_SUBSCRIBE_EVENT, &s) == 0;
}

bool wait_fd(int fd, int ms, bool want_in) {
    pollfd p{fd, short(POLLIN | POLLPRI | (want_in ? POLLOUT : 0)), 0};
    int r;
    do r = ::poll(&p, 1, ms);
    while (r < 0 && errno == EINTR);
    return r > 0;
}

}  // namespace

// ------------------------------------------------------------------ Port

bool Port::request(int n, std::string* err) {
    v4l2_requestbuffers rb{};
    rb.count = uint32_t(n);
    rb.type = type;
    rb.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd, VIDIOC_REQBUFS, &rb) < 0) { if (err) *err = errstr("REQBUFS"); return false; }
    b.assign(rb.count, B{});
    for (uint32_t i = 0; i < rb.count; ++i) {
        v4l2_plane pl[VIDEO_MAX_PLANES]{};
        v4l2_buffer vb{};
        vb.type = type;
        vb.memory = V4L2_MEMORY_MMAP;
        vb.index = i;
        vb.m.planes = pl;
        vb.length = VIDEO_MAX_PLANES;
        if (xioctl(fd, VIDIOC_QUERYBUF, &vb) < 0) { if (err) *err = errstr("QUERYBUF"); return false; }
        if (vb.length < 1 || vb.length > 2) { if (err) *err = "buffer with " + std::to_string(vb.length) + " planes"; return false; }
        b[i].n = int(vb.length);
        for (int k = 0; k < b[i].n; ++k) {
            void* p = ::mmap(nullptr, pl[k].length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, off_t(pl[k].m.mem_offset));
            if (p == MAP_FAILED) { if (err) *err = errstr("mmap"); return false; }
            b[i].p[k] = static_cast<uint8_t*>(p);
            b[i].len[k] = pl[k].length;
        }
    }
    return true;
}

void Port::release() {
    if (fd < 0) return;
    stream(false);
    for (auto& x : b)
        for (int k = 0; k < 2; ++k)
            if (x.p[k]) ::munmap(x.p[k], x.len[k]);
    if (!b.empty()) {
        v4l2_requestbuffers rb{};
        rb.type = type;
        rb.memory = V4L2_MEMORY_MMAP;
        xioctl(fd, VIDIOC_REQBUFS, &rb);
    }
    b.clear();
}

bool Port::queue(int i, size_t used0, size_t used1, int64_t ts, uint32_t flags) {
    v4l2_plane pl[VIDEO_MAX_PLANES]{};
    v4l2_buffer vb{};
    vb.type = type;
    vb.memory = V4L2_MEMORY_MMAP;
    vb.index = uint32_t(i);
    vb.m.planes = pl;
    vb.length = uint32_t(b[size_t(i)].n);
    vb.flags = flags;
    vb.timestamp.tv_sec = ts / 1000000;
    vb.timestamp.tv_usec = ts % 1000000;
    pl[0].bytesused = uint32_t(used0);
    pl[1].bytesused = uint32_t(used1);
    for (int k = 0; k < b[size_t(i)].n; ++k) pl[k].length = uint32_t(b[size_t(i)].len[k]);
    if (xioctl(fd, VIDIOC_QBUF, &vb) < 0) return false;
    b[size_t(i)].queued = true;
    return true;
}

int Port::dequeue(size_t& used, int64_t& ts, uint32_t& flags) {
    v4l2_plane pl[VIDEO_MAX_PLANES]{};
    v4l2_buffer vb{};
    vb.type = type;
    vb.memory = V4L2_MEMORY_MMAP;
    vb.m.planes = pl;
    vb.length = VIDEO_MAX_PLANES;
    if (xioctl(fd, VIDIOC_DQBUF, &vb) < 0) return errno == EAGAIN ? -1 : -2;
    if (vb.index >= b.size()) return -2;
    b[vb.index].queued = false;
    used = pl[0].bytesused;
    ts = int64_t(vb.timestamp.tv_sec) * 1000000 + vb.timestamp.tv_usec;
    flags = vb.flags;
    return int(vb.index);
}

bool Port::stream(bool start) {
    if (start == on) return true;
    int t = int(type);
    if (xioctl(fd, start ? VIDIOC_STREAMON : VIDIOC_STREAMOFF, &t) < 0) return false;
    on = start;
    if (!start)
        for (auto& x : b) x.queued = false;  // STREAMOFF hands every buffer back
    return true;
}

int Port::free_index() const {
    for (size_t i = 0; i < b.size(); ++i)
        if (!b[i].queued) return int(i);
    return -1;
}

int Port::queued() const {
    int n = 0;
    for (auto& x : b) n += x.queued;
    return n;
}

size_t Port::bytes() const {
    size_t n = 0;
    for (auto& x : b) n += x.len[0] + x.len[1];
    return n;
}

std::string find_node(const char* name, const char* fallback) {
    std::string found;
    if (DIR* d = ::opendir("/sys/class/video4linux")) {
        while (dirent* e = ::readdir(d)) {
            if (std::strncmp(e->d_name, "video", 5) != 0) continue;
            std::ifstream f(std::string("/sys/class/video4linux/") + e->d_name + "/name");
            std::string n;
            if (std::getline(f, n) && n == name) { found = std::string("/dev/") + e->d_name; break; }
        }
        ::closedir(d);
    }
    return found.empty() ? fallback : found;
}

// ------------------------------------------------------------------ Decoder

bool Decoder::open(const DecCfg& c, std::string* err) {
    close();
    c_ = c;
    if (c_.dev.empty()) c_.dev = find_node("mvxdec", "/dev/video0");  // looked up at every open: a module reload can renumber
    fd_ = ::open(c_.dev.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) { if (err) *err = errstr(c_.dev.c_str()); return false; }
    in_.fd = cap_.fd = fd_;
    in_.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    cap_.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    subscribe(fd_, V4L2_EVENT_SOURCE_CHANGE);
    subscribe(fd_, V4L2_EVENT_EOS);
    if (!set_fmt(fd_, in_.type, c.hevc ? V4L2_PIX_FMT_HEVC : V4L2_PIX_FMT_H264, c.w, c.h, c.in_size, nullptr)) {
        if (err) *err = errstr("S_FMT bitstream");
        close();
        return false;
    }
    set_ctrl(fd_, kCidNaluFormat, 1);
    if (c.reorder >= 0) set_ctrl(fd_, kCidFrameReordering, c.reorder);
    if (c.priority >= 0) set_ctrl(fd_, kCidPriority, c.priority);
    if (c.job_frames >= 0) set_ctrl(fd_, kCidJobFrames, c.job_frames);
    if (!in_.request(c.in_bufs, err) || !setup_capture(err) || !in_.stream(true)) {
        if (err && err->empty()) *err = errstr("decoder start");
        close();
        return false;
    }
    return true;
}

// (re)creates the picture queue for the size the VPU reports: at open() from the hint, again after the stream's
// headers (SOURCE_CHANGE) with the real size and the number of pictures this stream needs
bool Decoder::setup_capture(std::string* err) {
    cap_.release();
    // the picture format at the stream's size (the driver keeps the source size on the capture port anyway); a smaller
    // out_w x out_h is the VPU's downscaler (DSL): S_SELECTION COMPOSE on the capture port (mvx_set_scale), then the
    // port reports the scaled size. S_FMT alone at the smaller size does not scale (the driver resets it to the source).
    const int w = src_w_ > 0 ? src_w_ : c_.w, h = src_h_ > 0 ? src_h_ : c_.h;
    v4l2_format f{};
    if (!set_fmt(fd_, cap_.type, c_.rgb ? V4L2_PIX_FMT_RGB24 : V4L2_PIX_FMT_NV12, w, h, 0, &f)) {
        if (err) *err = errstr("S_FMT picture");
        return false;
    }
    if (c_.out_w > 0 && c_.out_h > 0 && (c_.out_w != int(f.fmt.pix_mp.width) || c_.out_h != int(f.fmt.pix_mp.height))) {
        v4l2_selection sel{};
        sel.type = cap_.type;
        sel.target = V4L2_SEL_TGT_COMPOSE;
        sel.r.width = uint32_t(c_.out_w);
        sel.r.height = uint32_t(c_.out_h);
        f = v4l2_format{};
        f.type = cap_.type;
        if (xioctl(fd_, VIDIOC_S_SELECTION, &sel) < 0 || xioctl(fd_, VIDIOC_G_FMT, &f) < 0) {
            if (err) *err = errstr("S_SELECTION (VPU downscale)");
            return false;
        }
    }
    w_ = int(f.fmt.pix_mp.width);
    h_ = int(f.fmt.pix_mp.height);
    stride_ = int(f.fmt.pix_mp.plane_fmt[0].bytesperline);
    const int need = get_ctrl(fd_, V4L2_CID_MIN_BUFFERS_FOR_CAPTURE, 1);
    if (!cap_.request(need + c_.extra, err)) return false;
    for (size_t i = 0; i < cap_.b.size(); ++i)
        if (!cap_.queue(int(i), 0, 0, 0, 0)) { if (err) *err = errstr("QBUF picture"); return false; }
    if (!cap_.stream(true)) { if (err) *err = errstr("STREAMON picture"); return false; }
    char s[160];
    std::snprintf(s, sizeof s, "%dx%d stride %d, %zu pictures of %zu KB (VPU minimum %d), %zu bitstream buffers of %zu KB",
                  w_, h_, stride_, cap_.b.size(), cap_.b.empty() ? 0 : (cap_.b[0].len[0] + cap_.b[0].len[1]) >> 10, need,
                  in_.b.size(), in_.b.empty() ? 0 : in_.b[0].len[0] >> 10);
    info_ = s;
    return true;
}

bool Decoder::events() {
    for (;;) {
        v4l2_event e{};
        if (xioctl(fd_, VIDIOC_DQEVENT, &e) < 0) return true;
        if (e.type == V4L2_EVENT_EOS) eos_ = true;
        if (e.type == V4L2_EVENT_SOURCE_CHANGE) {
            v4l2_format f{};
            f.type = cap_.type;
            if (xioctl(fd_, VIDIOC_G_FMT, &f) == 0) {
                w_ = int(f.fmt.pix_mp.width);
                h_ = int(f.fmt.pix_mp.height);
                if (c_.out_w <= 0) { src_w_ = w_; src_h_ = h_; }  // scaled: the port shows the DSL size, keep the hint
            }
            ++reconfigs_;
            if (!setup_capture(nullptr)) return false;
        }
    }
}

void Decoder::close() {
    if (fd_ < 0) return;
    in_.release();
    cap_.release();
    ::close(fd_);
    fd_ = in_.fd = cap_.fd = -1;
    w_ = h_ = stride_ = src_w_ = src_h_ = 0;
    eos_ = false;
}

int Decoder::send(const uint8_t* d, size_t n, int64_t pts) {
    size_t used;
    int64_t ts;
    uint32_t fl;
    while (in_.dequeue(used, ts, fl) >= 0) {}  // bitstream buffers the VPU has consumed
    const int i = in_.free_index();
    if (i < 0) return 1;
    Port::B& b = in_.b[size_t(i)];
    if (n > b.len[0]) return -1;  // an access unit larger than the buffer: the caller reopens with a bigger in_size
    std::memcpy(b.p[0], d, n);
    // one whole access unit per buffer: with the start-code NALU format the driver passes end-of-frame to the
    // firmware only for this flag (mvx_v4l2_buffer.c); without it a picture leaves when the next unit arrives
    return in_.queue(i, n, 0, pts, V4L2_BUF_FLAG_KEYFRAME) ? 0 : -1;
}

int Decoder::recv(DecFrame& f) {
    if (!events()) return -1;
    for (;;) {
        size_t used;
        int64_t ts;
        uint32_t fl;
        const int i = cap_.dequeue(used, ts, fl);
        if (i == -2) return -1;
        if (i < 0) return eos_ ? -1 : 0;
        if (used == 0 || (fl & kFlagNeedRealloc)) {  // an empty picture (flush, size change): straight back
            if (cap_.on) cap_.queue(i, 0, 0, 0, 0);
            continue;
        }
        f.index = i;
        f.data = cap_.b[size_t(i)].p[0];
        f.uv = cap_.b[size_t(i)].p[1];
        f.used = used;
        f.w = w_;
        f.h = h_;
        f.stride = stride_;
        f.pts = ts;
        f.flags = fl;
        return 1;
    }
}

void Decoder::release(const DecFrame& f) {
    if (f.index >= 0 && size_t(f.index) < cap_.b.size() && cap_.on && !cap_.b[size_t(f.index)].queued) cap_.queue(f.index, 0, 0, 0, 0);
}

bool Decoder::wait(int ms, bool want_in) { return wait_fd(fd_, ms, want_in); }

// ------------------------------------------------------------------ Encoder

bool Encoder::open(const EncCfg& c, std::string* err) {
    close();
    c_ = c;
    if (c_.dev.empty()) c_.dev = find_node("mvxenc", "/dev/video1");
    fd_ = ::open(c_.dev.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) { if (err) *err = errstr(c_.dev.c_str()); return false; }
    in_.fd = cap_.fd = fd_;
    in_.type = V4L2_BUF_TYPE_VIDEO_OUTPUT_MPLANE;
    cap_.type = V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE;
    v4l2_format f{};
    if (!set_fmt(fd_, in_.type, V4L2_PIX_FMT_NV12, c.w, c.h, 0, &f) ||
        !set_fmt(fd_, cap_.type, V4L2_PIX_FMT_H264, c.w, c.h, c.out_size, nullptr)) {
        if (err) *err = errstr("S_FMT");
        close();
        return false;
    }
    stride_ = int(f.fmt.pix_mp.plane_fmt[0].bytesperline);
    used_[0] = f.fmt.pix_mp.plane_fmt[0].sizeimage;
    used_[1] = f.fmt.pix_mp.num_planes > 1 ? f.fmt.pix_mp.plane_fmt[1].sizeimage : 0;
    v4l2_streamparm sp{};
    sp.type = in_.type;
    sp.parm.output.timeperframe.numerator = 1;
    sp.parm.output.timeperframe.denominator = uint32_t(c.fps > 0 ? c.fps : 15);
    xioctl(fd_, VIDIOC_S_PARM, &sp);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_H264_PROFILE, V4L2_MPEG_VIDEO_H264_PROFILE_HIGH);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_H264_LEVEL, V4L2_MPEG_VIDEO_H264_LEVEL_4_1);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_H264_ENTROPY_MODE, V4L2_MPEG_VIDEO_H264_ENTROPY_MODE_CABAC);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_B_FRAMES, 0);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_GOP_SIZE, c.gop);
    set_ctrl(fd_, kCidGopType, 2);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_FRAME_RC_ENABLE, 1);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_BITRATE_MODE, V4L2_MPEG_VIDEO_BITRATE_MODE_VBR);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_BITRATE, c.kbps * 1000);
    set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_BITRATE_PEAK, c.kbps * 1500);
    set_ctrl(fd_, kCidNaluFormat, 1);
    if (c.priority >= 0) set_ctrl(fd_, kCidPriority, c.priority);
    if (c.job_frames >= 0) set_ctrl(fd_, kCidJobFrames, c.job_frames);
    const int need = get_ctrl(fd_, V4L2_CID_MIN_BUFFERS_FOR_OUTPUT, 2);
    if (!in_.request(c.in_bufs > 0 ? c.in_bufs : need + 1, err) || !cap_.request(c.out_bufs, err)) { close(); return false; }
    for (size_t i = 0; i < cap_.b.size(); ++i)
        if (!cap_.queue(int(i), 0, 0, 0, 0)) { if (err) *err = errstr("QBUF bitstream"); close(); return false; }
    if (!in_.stream(true) || !cap_.stream(true)) { if (err) *err = errstr("STREAMON"); close(); return false; }
    char s[160];
    std::snprintf(s, sizeof s, "%dx%d stride %d, %zu pictures of %zu KB (VPU minimum %d), %zu bitstream buffers of %zu KB",
                  c.w, c.h, stride_, in_.b.size(), (in_.b[0].len[0] + in_.b[0].len[1]) >> 10, need, cap_.b.size(),
                  cap_.b[0].len[0] >> 10);
    info_ = s;
    return true;
}

void Encoder::close() {
    if (fd_ < 0) return;
    in_.release();
    cap_.release();
    ::close(fd_);
    fd_ = in_.fd = cap_.fd = -1;
    held_.clear();
}

bool Encoder::picture(EncPicture& p) {
    size_t used;
    int64_t ts;
    uint32_t fl;
    while (in_.dequeue(used, ts, fl) >= 0) {}  // pictures the VPU has finished with
    int i = -1;
    for (size_t k = 0; k < in_.b.size() && i < 0; ++k)
        if (!in_.b[k].queued && !(k < held_.size() && held_[k])) i = int(k);
    if (i < 0) return false;
    p.index = i;
    p.y = in_.b[size_t(i)].p[0];
    p.uv = in_.b[size_t(i)].n > 1 ? in_.b[size_t(i)].p[1] : p.y + size_t(stride_) * size_t(c_.h);
    p.stride = stride_;
    return true;
}

void Encoder::hold(const EncPicture& p) {
    if (p.index < 0) return;
    if (held_.size() < in_.b.size()) held_.resize(in_.b.size(), 0);
    held_[size_t(p.index)] = 1;
}

bool Encoder::submit(const EncPicture& p, int64_t pts, bool idr) {
    if (size_t(p.index) < held_.size()) held_[size_t(p.index)] = 0;
    if (idr) set_ctrl(fd_, V4L2_CID_MPEG_VIDEO_FORCE_KEY_FRAME, 1);
    return in_.queue(p.index, used_[0], used_[1], pts, idr ? V4L2_BUF_FLAG_KEYFRAME : 0);
}

int Encoder::recv(EncPacket& k) {
    for (;;) {
        size_t used;
        int64_t ts;
        uint32_t fl;
        const int i = cap_.dequeue(used, ts, fl);
        if (i == -2) return -1;
        if (i < 0) return 0;
        if (used == 0) { cap_.queue(i, 0, 0, 0, 0); continue; }
        k.index = i;
        k.data = cap_.b[size_t(i)].p[0];
        k.size = used;
        k.pts = ts;
        k.key = (fl & V4L2_BUF_FLAG_KEYFRAME) != 0;
        k.flags = fl;
        return 1;
    }
}

void Encoder::release(const EncPacket& k) {
    if (k.index >= 0 && size_t(k.index) < cap_.b.size() && !cap_.b[size_t(k.index)].queued) cap_.queue(k.index, 0, 0, 0, 0);
}

bool Encoder::wait(int ms, bool want_in) { return wait_fd(fd_, ms, want_in); }

}  // namespace aibox::mvx
