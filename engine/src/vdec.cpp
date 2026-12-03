// In-process hardware decode on the RK3588: libavcodec *_rkmpp (MPP) gives DRM PRIME frames (NV12 in a dma-buf),
// RGA3 copies the NV12 (2K kept for plate crops) or converts it to RGB24, scaled to the snapshot size, straight into the frame pool buffer (no CPU pass over
// the pixels). Replaces the 2nd ffmpeg process of the pipeline (MPP NV12 -> CPU scale + RGB -> 2.7 MB/frame pipe).
// Stage 1 (RTSP -c copy -> NUT on a pipe) is unchanged.
#include "camera.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <poll.h>
#include <unistd.h>

#include "image.hpp"
#include "mvx.hpp"

#ifdef AIBOX_HAVE_LIBAV
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/dict.h>
#include <libavutil/hwcontext_drm.h>
#include <libavutil/log.h>
}
#include <rga/RgaApi.h>
#include <rga/im2d.h>
#endif

namespace aibox {

#ifdef AIBOX_HAVE_LIBAV

bool inproc_decode_built() { return true; }

namespace {

int read_fd(void* opaque, uint8_t* buf, int n) {
    const int fd = *static_cast<int*>(opaque);
    for (;;) {
        const ssize_t r = ::read(fd, buf, size_t(n));
        if (r > 0) return int(r);
        if (r == 0) return AVERROR_EOF;
        if (errno == EINTR) continue;
        return AVERROR(errno);
    }
}

AVPixelFormat pick_drm(AVCodecContext*, const AVPixelFormat* fmts) {
    for (const AVPixelFormat* p = fmts; *p != AV_PIX_FMT_NONE; ++p)
        if (*p == AV_PIX_FMT_DRM_PRIME) return *p;
    return fmts[0];
}

// RGA buffer handles of the destination buffers (frame pool buffers are reused, so each is imported once)
struct RgaDst {
    std::map<const uint8_t*, rga_buffer_handle_t> h;
    ~RgaDst() { for (auto& [p, x] : h) releasebuffer_handle(x); }
    rga_buffer_handle_t get(uint8_t* p, size_t size) {
        auto it = h.find(p);
        if (it != h.end()) return it->second;
        const rga_buffer_handle_t x = importbuffer_virtualaddr(p, int(size));
        if (x) h[p] = x;
        return x;
    }
};

struct Ctx {
    int fd = -1;
    AVIOContext* io = nullptr;
    AVFormatContext* fc = nullptr;
    AVCodecContext* cc = nullptr;
    AVPacket* pkt = nullptr;
    AVFrame* frm = nullptr;
    ~Ctx() {
        av_frame_free(&frm);
        av_packet_free(&pkt);
        avcodec_free_context(&cc);
        avformat_close_input(&fc);  // custom I/O: the AVIOContext is ours to free
        if (io) av_freep(&io->buffer);
        avio_context_free(&io);
    }
};

bool is_annexb(const uint8_t* p, int n) { return n >= 4 && p[0] == 0 && p[1] == 0 && (p[2] == 1 || (p[2] == 0 && p[3] == 1)); }

// The stream's parameter sets with start codes: Annex B extradata as it is, else out of avcC / hvcC. nal_len: bytes of
// the NAL length field of the packets (0 = the packets are Annex B already).
std::vector<uint8_t> annexb_headers(const AVCodecParameters* par, int& nal_len) {
    std::vector<uint8_t> out;
    nal_len = 0;
    const uint8_t* e = par->extradata;
    const int n = par->extradata_size;
    if (!e || n < 4) return out;
    if (is_annexb(e, n)) { out.assign(e, e + n); return out; }
    auto put = [&](const uint8_t* d, int len) {
        out.insert(out.end(), {0, 0, 0, 1});
        out.insert(out.end(), d, d + len);
    };
    auto sets = [&](int& i, int cnt) {
        for (int k = 0; k < cnt && i + 2 <= n; ++k) {
            const int len = (e[i] << 8) | e[i + 1];
            i += 2;
            if (i + len > n) return false;
            put(e + i, len);
            i += len;
        }
        return true;
    };
    if (par->codec_id == AV_CODEC_ID_H264 && e[0] == 1 && n >= 7) {
        nal_len = (e[4] & 3) + 1;
        int i = 6;
        if (!sets(i, e[5] & 0x1f) || i >= n) return out;  // SPS
        const int npps = e[i++];
        sets(i, npps);
    } else if (par->codec_id == AV_CODEC_ID_HEVC && n >= 23) {
        nal_len = (e[21] & 3) + 1;
        int i = 23;
        for (int a = 0; a < e[22] && i + 3 <= n; ++a) {
            const int cnt = (e[i + 1] << 8) | e[i + 2];
            i += 3;
            if (!sets(i, cnt)) break;
        }
    }
    return out;
}

// length-prefixed NAL units -> start codes, appended to out
void to_annexb(const uint8_t* p, int n, int nal_len, std::vector<uint8_t>& out) {
    int i = 0;
    while (i + nal_len <= n) {
        uint32_t len = 0;
        for (int k = 0; k < nal_len; ++k) len = (len << 8) | p[i + k];
        i += nal_len;
        if (len > uint32_t(n - i)) break;
        out.insert(out.end(), {0, 0, 0, 1});
        out.insert(out.end(), p + i, p + i + len);
        i += int(len);
    }
}

// an Annex B access unit that carries its own SPS
bool has_sps(const uint8_t* p, int n, bool hevc) {
    for (int i = 0; i + 3 < n; ++i)
        if (p[i] == 0 && p[i + 1] == 0 && p[i + 2] == 1) {
            const int t = hevc ? (p[i + 3] >> 1) & 0x3f : p[i + 3] & 0x1f;
            if (t == (hevc ? 33 : 7)) return true;
            if (hevc ? t < 32 : (t == 1 || t == 5)) return false;  // a slice: the headers would have come before it
            i += 2;
        }
    return false;
}

}  // namespace

int Camera::vdec_loop(int my_fd) {
    static const bool quiet = [] { av_log_set_level(AV_LOG_FATAL); return true; }();
    (void)quiet;
    Ctx x;
    x.fd = my_fd;
    constexpr int kIoBuf = 1 << 15;
    auto* iobuf = static_cast<uint8_t*>(av_malloc(kIoBuf));
    x.io = avio_alloc_context(iobuf, kIoBuf, 0, &x.fd, read_fd, nullptr, nullptr);
    x.fc = avformat_alloc_context();
    if (!x.io || !x.fc) return 0;
    x.fc->pb = x.io;
    // low latency, as the old stage 2 (-probesize 32 -analyzeduration 0): NUT headers carry the codec parameters
    x.fc->flags |= AVFMT_FLAG_CUSTOM_IO | AVFMT_FLAG_NOBUFFER;
    x.fc->probesize = 32;
    x.fc->max_analyze_duration = 0;
    if (avformat_open_input(&x.fc, nullptr, av_find_input_format("nut"), nullptr) < 0) return 0;  // fc freed on error
    int si = -1;
    for (unsigned i = 0; i < x.fc->nb_streams; ++i)
        if (x.fc->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) { si = int(i); break; }
    if (si < 0) return 0;
    AVStream* st = x.fc->streams[si];
    const std::string dname = dec.codec + "_rkmpp";
    const AVCodec* codec = avcodec_find_decoder_by_name(dname.c_str());
    if (!codec) { logf("warn", "camera %s: no %s decoder, using the ffmpeg pipeline", id.c_str(), dname.c_str()); return 1; }
    x.cc = avcodec_alloc_context3(codec);
    if (!x.cc || avcodec_parameters_to_context(x.cc, st->codecpar) < 0) return 0;
    x.cc->get_format = pick_drm;  // NV12 stays in the MPP dma-buf; RGA reads it there
    x.cc->flags |= AV_CODEC_FLAG_LOW_DELAY;
    AVDictionary* opt = nullptr;
    av_dict_set(&opt, "afbc", "off", 0);  // plain NV12 (RGA3 output path below expects a linear layout)
    const int oe = avcodec_open2(x.cc, codec, &opt);
    av_dict_free(&opt);
    if (oe < 0) { logf("warn", "camera %s: %s open failed, using the ffmpeg pipeline", id.c_str(), dname.c_str()); return 1; }
    x.pkt = av_packet_alloc();
    x.frm = av_frame_alloc();
    if (!x.pkt || !x.frm) return 0;
    // RGA3 cores only: they address all of the 8 GB (RGA2 is limited to 32-bit addresses)
    imconfig(IM_CONFIG_SCHEDULER_CORE, IM_SCHEDULER_RGA3_CORE0 | IM_SCHEDULER_RGA3_CORE1);
    // frame format of this run (start(): frame_nv12_, the pool's frames are sized for it): NV12 = RGA copies (or
    // scales) MPP's NV12 into the frame, the full 2K picture for plate crops; RGB24 = RGA converts + scales
    const bool nv12 = frame_nv12_;

    // fps cap (as the old select filter): first frame of each 1/fps slot of the stream clock; none at >= source rate
    const bool cap = dec.fps > 0 && !(dec.src_fps > 0 && dec.fps >= dec.src_fps * 0.97);
    const double tb = av_q2d(st->time_base);
    double prev_sel = NAN;
    // RGA writes RGB888 rows of a 16-pixel aligned stride: other snapshot widths go through a staging buffer
    const int dstride = (sw + 15) & ~15;
    std::vector<uint8_t> staging;
    RgaDst dsts;
    bool checked = false;
    int sent_without_frame = 0;  // first-frame watchdog: a decoder that never gives a frame must not hang the camera

    auto convert = [&](const AVFrame* f, Frame& fr) -> bool {
        uint8_t* out = fr.px();
        if (f->format != AV_PIX_FMT_DRM_PRIME || !f->data[0]) return false;
        const auto* d = reinterpret_cast<const AVDRMFrameDescriptor*>(f->data[0]);
        if (d->nb_objects < 1 || d->nb_layers < 1 || d->layers[0].nb_planes < 2) return false;
        const AVDRMPlaneDescriptor& y = d->layers[0].planes[0];
        const AVDRMPlaneDescriptor& uv = d->layers[0].planes[1];
        const int wst = int(y.pitch), hst = y.pitch ? int((uv.offset - y.offset) / y.pitch) : 0;
        if (wst < f->width || hst < f->height) return false;
        const rga_buffer_handle_t sh_ = importbuffer_fd(d->objects[0].fd, int(d->objects[0].size));
        if (!sh_) return false;
        if (nv12) {  // NV12 frame (sw % 16 == 0, Camera::nv12_now): Y rows of sw bytes, then interleaved UV
            // dma-buf frame (Camera::acquire): imported by fd for this copy (its cache kept coherent by the dma-buf
            // sync bracket); else the plain-memory frame by virtual address (handle cached per buffer)
            if (fr.dma) fr.dma->end_cpu();  // the CPU is done with it: RGA writes now
            const rga_buffer_handle_t dh = fr.dma ? importbuffer_fd(fr.dma->fd, int(fr.dma->size))
                                                  : dsts.get(out, nv12_bytes(sw, sh));
            bool ok = false;
            if (dh) {
                rga_buffer_t src = wrapbuffer_handle(sh_, f->width, f->height, RK_FORMAT_YCbCr_420_SP, wst, hst);
                rga_buffer_t dst = wrapbuffer_handle(dh, sw, sh, RK_FORMAT_YCbCr_420_SP, sw, sh);
                ok = (f->width == sw && f->height == sh ? imcopy(src, dst) : imresize(src, dst)) == IM_STATUS_SUCCESS;
                if (fr.dma) releasebuffer_handle(dh);
            }
            releasebuffer_handle(sh_);
            if (ok && fr.dma) fr.dma->begin_cpu_read();  // invalidate: the CPU reads what RGA wrote
            return ok;
        }
        uint8_t* target = out;
        if (dstride != sw) {
            staging.resize(size_t(dstride) * sh * 3);
            target = staging.data();
        }
        const rga_buffer_handle_t dh = dsts.get(target, size_t(dstride) * sh * 3);
        bool ok = false;
        if (dh) {
            rga_buffer_t src = wrapbuffer_handle(sh_, f->width, f->height, RK_FORMAT_YCbCr_420_SP, wst, hst);
            rga_buffer_t dst = wrapbuffer_handle(dh, sw, sh, RK_FORMAT_RGB_888, dstride, sh);
            ok = imresize(src, dst) == IM_STATUS_SUCCESS;
        }
        releasebuffer_handle(sh_);
        if (ok && target != out)
            for (int r = 0; r < sh; ++r)
                std::memcpy(out + size_t(r) * sw * 3, target + size_t(r) * dstride * 3, size_t(sw) * 3);
        return ok;
    };
    // AIBOX_LAT_DEBUG: packet read -> decoded frame latency (by pts) and packets inside the decoder, logged every 10 s
    static const bool lat_dbg = std::getenv("AIBOX_LAT_DEBUG") != nullptr;
    std::deque<std::pair<int64_t, double>> lat_in;
    size_t lat_inflight_max = 0;

    auto drain = [&]() -> int {  // 0 = ok, 1 = fall back, -1 = stream ended / error
        for (;;) {
            const int r = avcodec_receive_frame(x.cc, x.frm);
            if (r == AVERROR(EAGAIN)) return 0;
            if (r == AVERROR_EOF) return -1;
            if (r < 0) return 0;  // a broken frame: carry on with the next packet
            AVFrame* f = x.frm;
            if (!checked && f->format != AV_PIX_FMT_DRM_PRIME) {
                logf("warn", "camera %s: MPP gave pixel format %d instead of DRM PRIME, using the ffmpeg pipeline",
                     id.c_str(), f->format);
                av_frame_unref(f);
                return 1;
            }
            if (cap) {
                const int64_t ts = f->best_effort_timestamp != AV_NOPTS_VALUE ? f->best_effort_timestamp : f->pts;
                if (ts != AV_NOPTS_VALUE) {
                    const double t = double(ts) * tb;
                    if (!std::isnan(prev_sel) && std::floor(t * dec.fps) <= std::floor(prev_sel * dec.fps)) {
                        av_frame_unref(f);
                        continue;
                    }
                    prev_sel = t;
                }
            }
            FramePtr fr = acquire();
            if (!fr) {  // every frame buffer is in flight: drop this frame
                ++decoded;
                ++dropped;
                last_frame = mono_ms();
                got_frame = true;
                av_frame_unref(f);
                continue;
            }
            const bool ok = convert(f, *fr);
            av_frame_unref(f);
            if (!checked) {
                if (!ok && nv12) {
                    logf("warn", "camera %s: RGA NV12 copy %dx%d failed, decoding to RGB24", id.c_str(), sw, sh);
                    return 2;  // nv12_ok_ = false: the restart decodes to RGB
                }
                if (!ok) {
                    logf("warn", "camera %s: RGA NV12 -> RGB24 %dx%d failed, using the ffmpeg pipeline", id.c_str(), sw, sh);
                    return 1;
                }
                checked = true;
                logf("info", "camera %s: in-process MPP decode + RGA, %s %dx%d", id.c_str(), nv12 ? "NV12" : "RGB24", sw, sh);
            }
            if (!ok) continue;  // a frame RGA could not take: the frame buffer goes back to the pool unused
            if (!deliver(fr)) return -1;
        }
    };

    for (;;) {
        const int r = av_read_frame(x.fc, x.pkt);
        if (r < 0) return 0;  // pipe closed (stage 1 exited / stop()): the watchdog restarts the camera
        if (x.pkt->stream_index != si) { av_packet_unref(x.pkt); continue; }
        if (lat_dbg) {
            lat_in.emplace_back(x.pkt->pts, mono_ms());
            if (lat_in.size() > 256) lat_in.pop_front();
            lat_inflight_max = std::max(lat_inflight_max, lat_in.size());
        }
        for (;;) {
            const int s = avcodec_send_packet(x.cc, x.pkt);
            if (s == AVERROR(EAGAIN)) {  // decoder full: take frames out, then resend this packet
                const int d = drain();
                if (d > 0) return 1;
                if (d < 0) return 0;
                continue;
            }
            break;  // sent, or a broken packet (skipped like the CLI decoder does)
        }
        av_packet_unref(x.pkt);
        const int d = drain();
        if (d > 0) return 1;
        if (d < 0) return 0;
        if (!checked && ++sent_without_frame >= 90) {  // ~6 s at 15 fps (a frame normally comes after 1-3 packets)
            logf("warn", "camera %s: no frame from MPP after %d packets, using the ffmpeg pipeline", id.c_str(),
                 sent_without_frame);
            return 1;
        }
    }
}

#else  // built without libav / librga: always the 2-stage ffmpeg pipeline

bool inproc_decode_built() { return false; }
int Camera::vdec_loop(int) { return 1; }

#endif

}  // namespace aibox
