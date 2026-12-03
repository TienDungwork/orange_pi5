#include "mppjpeg.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>

#ifdef AIBOX_HAVE_MPP
#include <rockchip/mpp_buffer.h>
#include <rockchip/mpp_frame.h>
#include <rockchip/mpp_log.h>
#include <rockchip/mpp_meta.h>
#include <rockchip/mpp_packet.h>
#include <rockchip/rk_mpi.h>
#include <rockchip/rk_venc_cfg.h>
#include <rockchip/rk_venc_rc.h>
#endif

namespace aibox {

#ifdef AIBOX_HAVE_MPP

static int align16(int v) { return (v + 15) & ~15; }

struct MppJpeg::Impl {
    MppCtx ctx = nullptr;
    MppApi* mpi = nullptr;
    MppEncCfg cfg = nullptr;
    MppBufferGroup grp = nullptr;
    MppBuffer in = nullptr, out = nullptr;
    int w = 0, h = 0, q = -1;
    size_t in_size = 0, out_size = 0;
    bool broken = false;

    ~Impl() { close(); }
    void close() {
        if (in) mpp_buffer_put(in);
        if (out) mpp_buffer_put(out);
        in = out = nullptr;
        if (cfg) mpp_enc_cfg_deinit(cfg);
        cfg = nullptr;
        if (ctx) mpp_destroy(ctx);
        ctx = nullptr;
        mpi = nullptr;
        if (grp) mpp_buffer_group_put(grp);
        grp = nullptr;
        w = h = 0;
        q = -1;
    }
    // (re)open for a size / quality
    bool open(int nw, int nh, int nq, std::string& err) {
        if (ctx && nw == w && nh == h && nq == q) return true;
        close();
        auto fail = [&](const char* what) { err = std::string("mpp jpeg: ") + what; close(); return false; };
        if (mpp_buffer_group_get_internal(&grp, MPP_BUFFER_TYPE_DRM) != MPP_OK) return fail("buffer group");
        const int hs = align16(nw), vs = align16(nh);
        in_size = size_t(hs) * vs * 3 / 2;
        out_size = std::max<size_t>(size_t(hs) * vs, 1 << 20);  // a JPEG of a frame is far below w x h bytes
        if (mpp_buffer_get(grp, &in, in_size) != MPP_OK || mpp_buffer_get(grp, &out, out_size) != MPP_OK)
            return fail("buffers");
        if (mpp_create(&ctx, &mpi) != MPP_OK || mpp_init(ctx, MPP_CTX_ENC, MPP_VIDEO_CodingMJPEG) != MPP_OK)
            return fail("init");
        if (mpp_enc_cfg_init(&cfg) != MPP_OK || mpi->control(ctx, MPP_ENC_GET_CFG, cfg) != MPP_OK) return fail("cfg");
        mpp_enc_cfg_set_s32(cfg, "prep:width", nw);
        mpp_enc_cfg_set_s32(cfg, "prep:height", nh);
        mpp_enc_cfg_set_s32(cfg, "prep:hor_stride", hs);
        mpp_enc_cfg_set_s32(cfg, "prep:ver_stride", vs);
        mpp_enc_cfg_set_s32(cfg, "prep:format", MPP_FMT_YUV420SP);
        mpp_enc_cfg_set_s32(cfg, "rc:mode", MPP_ENC_RC_MODE_FIXQP);
        mpp_enc_cfg_set_s32(cfg, "jpeg:q_factor", nq);
        mpp_enc_cfg_set_s32(cfg, "jpeg:qf_max", nq);
        mpp_enc_cfg_set_s32(cfg, "jpeg:qf_min", nq);
        if (mpi->control(ctx, MPP_ENC_SET_CFG, cfg) != MPP_OK) return fail("set cfg");
        w = nw;
        h = nh;
        q = nq;
        return true;
    }
    // one frame in buf (hor / ver stride = w / h aligned to 16) -> out
    bool encode(MppBuffer buf, int fw, int fh, std::string& o, std::string& err) {
        const int hs = align16(fw), vs = align16(fh);
        MppFrame frame = nullptr;
        MppPacket pkt = nullptr;
        bool ok = false;
        if (mpp_frame_init(&frame) == MPP_OK) {
            mpp_frame_set_width(frame, RK_U32(fw));
            mpp_frame_set_height(frame, RK_U32(fh));
            mpp_frame_set_hor_stride(frame, RK_U32(hs));
            mpp_frame_set_ver_stride(frame, RK_U32(vs));
            mpp_frame_set_fmt(frame, MPP_FMT_YUV420SP);
            mpp_frame_set_buffer(frame, buf);
            mpp_frame_set_eos(frame, 0);
            mpp_packet_init_with_buffer(&pkt, this->out);
            mpp_packet_set_length(pkt, 0);
            mpp_meta_set_packet(mpp_frame_get_meta(frame), KEY_OUTPUT_PACKET, pkt);  // JPEG: written into our buffer
            if (mpi->encode_put_frame(ctx, frame) == MPP_OK) {
                MppPacket got = nullptr;
                if (mpi->encode_get_packet(ctx, &got) == MPP_OK && got) {
                    const size_t n = mpp_packet_get_length(got);
                    const auto* p = static_cast<const char*>(mpp_packet_get_pos(got));
                    if (p && n > 0) { o.assign(p, n); ok = true; }
                    if (got != pkt) mpp_packet_deinit(&got);
                }
            }
            mpp_frame_deinit(&frame);
        }
        if (pkt) mpp_packet_deinit(&pkt);
        if (!ok) {
            err = "mpp jpeg: encode failed";
            close();  // reopened on the next call
        }
        return ok;
    }
};

MppJpeg::MppJpeg() : p_(new Impl()) {
    // MPP prints 2 info lines per encoder (re)open, i.e. per event image / crop size: ~27 lines/s at 7 cameras that
    // journald (microSD) cannot keep up with, and a full stderr pipe stalls the engine
    static std::once_flag quiet;
    std::call_once(quiet, [] { mpp_set_log_level(MPP_LOG_WARN); });
}
MppJpeg::~MppJpeg() = default;
bool MppJpeg::built() { return true; }

bool MppJpeg::encode_nv12(const uint8_t* nv12, int w, int h, int quality, std::string& out, std::string& err) {
    Impl& s = *p_;
    if (s.broken) { err = "mpp jpeg: unavailable"; return false; }
    if (!nv12 || w < 16 || h < 16 || (w & 1) || (h & 1)) { err = "mpp jpeg: bad size"; return false; }
    if (!s.open(w, h, std::max(1, std::min(99, quality)), err)) { s.broken = true; return false; }
    const int hs = align16(w), vs = align16(h);
    auto* dst = static_cast<uint8_t*>(mpp_buffer_get_ptr(s.in));
    if (hs == w) {
        std::memcpy(dst, nv12, size_t(w) * h);  // Y
    } else {
        for (int y = 0; y < h; ++y) std::memcpy(dst + size_t(y) * hs, nv12 + size_t(y) * w, size_t(w));
    }
    uint8_t* uv = dst + size_t(hs) * vs;
    const uint8_t* suv = nv12 + size_t(w) * h;
    if (hs == w) std::memcpy(uv, suv, size_t(w) * h / 2);
    else for (int y = 0; y < h / 2; ++y) std::memcpy(uv + size_t(y) * hs, suv + size_t(y) * w, size_t(w));
    return s.encode(s.in, w, h, out, err);
}

bool MppJpeg::encode_nv12_fd(int fd, size_t size, int w, int h, int quality, std::string& out, std::string& err) {
    Impl& s = *p_;
    if (s.broken) { err = "mpp jpeg: unavailable"; return false; }
    // the frame's own layout must be MPP's: Y rows of w = hor_stride, UV right after h = ver_stride rows
    if (fd < 0 || w < 16 || h < 16 || w % 16 || h % 16 || size < size_t(w) * h * 3 / 2) {
        err = "mpp jpeg: frame not importable";
        return false;
    }
    if (!s.open(w, h, std::max(1, std::min(99, quality)), err)) { s.broken = true; return false; }
    MppBufferInfo info{};
    info.type = MPP_BUFFER_TYPE_EXT_DMA;
    info.fd = fd;
    info.size = size;
    MppBuffer buf = nullptr;
    if (mpp_buffer_import(&buf, &info) != MPP_OK || !buf) { err = "mpp jpeg: import failed"; return false; }
    const bool ok = s.encode(buf, w, h, out, err);
    mpp_buffer_put(buf);
    return ok;
}

#else

struct MppJpeg::Impl {};
MppJpeg::MppJpeg() : p_(new Impl()) {}
MppJpeg::~MppJpeg() = default;
bool MppJpeg::built() { return false; }
bool MppJpeg::encode_nv12(const uint8_t*, int, int, int, std::string&, std::string& err) {
    err = "built without MPP";
    return false;
}
bool MppJpeg::encode_nv12_fd(int, size_t, int, int, int, std::string&, std::string& err) {
    err = "built without MPP";
    return false;
}

#endif

}  // namespace aibox
