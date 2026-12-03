#include "image.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <csetjmp>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

#include "common.hpp"

#ifdef AIBOX_HAVE_LIBJPEG
#include <jpeglib.h>
#endif

namespace aibox {

// ------------------------------------------------------------------ resize
void resize_rgb(const uint8_t* src, int sw, int sh, uint8_t* dst, int dst_stride, int dw, int dh) {
    if (sw == 2 * dw && sh == 2 * dh) {  // exact 2x: 2x2 box filter (1280x720 -> 640x360)
        for (int y = 0; y < dh; ++y) {
            const uint8_t* r0 = src + size_t(2 * y) * sw * 3;
            const uint8_t* r1 = r0 + size_t(sw) * 3;
            uint8_t* d = dst + size_t(y) * dst_stride;
            for (int x = 0; x < dw; ++x, r0 += 6, r1 += 6, d += 3)
                for (int c = 0; c < 3; ++c) d[c] = uint8_t((r0[c] + r0[c + 3] + r1[c] + r1[c + 3] + 2) >> 2);
        }
        return;
    }
    // generic bilinear, 8-bit fixed point weights
    std::vector<int> x0(dw), xw(dw);
    for (int x = 0; x < dw; ++x) {
        float fx = (x + 0.5f) * sw / dw - 0.5f;
        fx = std::clamp(fx, 0.f, float(sw - 1));
        x0[x] = std::min(int(fx), sw - 2 < 0 ? 0 : sw - 2);
        xw[x] = int((fx - x0[x]) * 256);
    }
    for (int y = 0; y < dh; ++y) {
        float fy = std::clamp((y + 0.5f) * sh / dh - 0.5f, 0.f, float(sh - 1));
        const int y0 = std::min(int(fy), sh - 2 < 0 ? 0 : sh - 2);
        const int wy = int((fy - y0) * 256);
        const uint8_t* r0 = src + size_t(y0) * sw * 3;
        const uint8_t* r1 = src + size_t(std::min(y0 + 1, sh - 1)) * sw * 3;
        uint8_t* d = dst + size_t(y) * dst_stride;
        for (int x = 0; x < dw; ++x, d += 3) {
            const int a = x0[x] * 3, b = std::min(x0[x] + 1, sw - 1) * 3, wx = xw[x];
            for (int c = 0; c < 3; ++c) {
                const int top = r0[a + c] * (256 - wx) + r0[b + c] * wx;
                const int bot = r1[a + c] * (256 - wx) + r1[b + c] * wx;
                d[c] = uint8_t((top * (256 - wy) + bot * wy + (1 << 15)) >> 16);
            }
        }
    }
}

void copy_region_rgb(const uint8_t* src, int sw, int x0, int y0, int w, int h, std::vector<uint8_t>& out) {
    out.resize(size_t(w) * h * 3);
    for (int y = 0; y < h; ++y)
        std::memcpy(out.data() + size_t(y) * w * 3, src + (size_t(y0 + y) * sw + x0) * 3, size_t(w) * 3);
}

// ------------------------------------------------------------------ NV12
// BT.601 limited range, 16.16 fixed point: R = 1.164384 (Y-16) + 1.596027 (V-128), G = 1.164384 (Y-16)
// - 0.391762 (U-128) - 0.812968 (V-128), B = 1.164384 (Y-16) + 2.017232 (U-128).
static inline uint8_t clamp8(int v) { return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); }
static inline void yuv_px(int Y, int U, int V, uint8_t* d) {
    const int c = (Y - 16) * 76309 + 32768, u = U - 128, v = V - 128;
    d[0] = clamp8((c + 104597 * v) >> 16);
    d[1] = clamp8((c - 25675 * u - 53279 * v) >> 16);
    d[2] = clamp8((c + 132201 * u) >> 16);
}
static inline void nv12_px(const uint8_t* nv12, int w, int h, int x, int y, uint8_t* d) {
    const uint8_t* uv = nv12 + size_t(w) * h + size_t(y >> 1) * w + size_t(x & ~1);
    yuv_px(nv12[size_t(y) * w + x], uv[0], uv[1], d);
}

void nv12_to_rgb(const uint8_t* nv12, int w, int h, int x0, int y0, int rw, int rh, uint8_t* dst, int dst_stride) {
    for (int y = 0; y < rh; ++y) {
        const uint8_t* yr = nv12 + size_t(y0 + y) * w;
        const uint8_t* uvr = nv12 + size_t(w) * h + size_t((y0 + y) >> 1) * w;
        uint8_t* d = dst + size_t(y) * dst_stride;
        for (int x = x0; x < x0 + rw; ++x, d += 3) {
            const uint8_t* uv = uvr + (x & ~1);
            yuv_px(yr[x], uv[0], uv[1], d);
        }
    }
}

void copy_region_nv12(const uint8_t* nv12, int w, int h, int x0, int y0, int rw, int rh, std::vector<uint8_t>& out) {
    out.resize(size_t(rw) * rh * 3);
    nv12_to_rgb(nv12, w, h, x0, y0, rw, rh, out.data(), rw * 3);
}

void nv12_to_bgr0(const uint8_t* nv12, int w, int h, uint8_t* dst, int dst_stride) {
    for (int y = 0; y < h; ++y) {
        const uint8_t* yr = nv12 + size_t(y) * w;
        const uint8_t* uvr = nv12 + size_t(w) * h + size_t(y >> 1) * w;
        uint8_t* d = dst + size_t(y) * dst_stride;
        for (int x = 0; x < w; ++x, d += 4) {
            uint8_t p[3];
            const uint8_t* uv = uvr + (x & ~1);
            yuv_px(yr[x], uv[0], uv[1], p);
            d[0] = p[2]; d[1] = p[1]; d[2] = p[0]; d[3] = 0;
        }
    }
}

// resize_rgb's sampling with each source pixel converted on the fly (only the 4 pixels an output pixel reads)
void resize_nv12_rgb(const uint8_t* nv12, int sw, int sh, uint8_t* dst, int dst_stride, int dw, int dh) {
    if (sw == 2 * dw && sh == 2 * dh) {  // exact 2x: 2x2 box filter
        for (int y = 0; y < dh; ++y) {
            uint8_t* d = dst + size_t(y) * dst_stride;
            for (int x = 0; x < dw; ++x, d += 3) {
                uint8_t p[4][3];
                nv12_px(nv12, sw, sh, 2 * x, 2 * y, p[0]);
                nv12_px(nv12, sw, sh, 2 * x + 1, 2 * y, p[1]);
                nv12_px(nv12, sw, sh, 2 * x, 2 * y + 1, p[2]);
                nv12_px(nv12, sw, sh, 2 * x + 1, 2 * y + 1, p[3]);
                for (int c = 0; c < 3; ++c) d[c] = uint8_t((p[0][c] + p[1][c] + p[2][c] + p[3][c] + 2) >> 2);
            }
        }
        return;
    }
    std::vector<int> x0(dw), xw(dw);
    for (int x = 0; x < dw; ++x) {
        float fx = (x + 0.5f) * sw / dw - 0.5f;
        fx = std::clamp(fx, 0.f, float(sw - 1));
        x0[x] = std::min(int(fx), sw - 2 < 0 ? 0 : sw - 2);
        xw[x] = int((fx - x0[x]) * 256);
    }
    for (int y = 0; y < dh; ++y) {
        float fy = std::clamp((y + 0.5f) * sh / dh - 0.5f, 0.f, float(sh - 1));
        const int y0 = std::min(int(fy), sh - 2 < 0 ? 0 : sh - 2);
        const int y1 = std::min(y0 + 1, sh - 1);
        const int wy = int((fy - y0) * 256);
        uint8_t* d = dst + size_t(y) * dst_stride;
        for (int x = 0; x < dw; ++x, d += 3) {
            const int a = x0[x], b = std::min(x0[x] + 1, sw - 1), wx = xw[x];
            uint8_t p00[3], p01[3], p10[3], p11[3];
            nv12_px(nv12, sw, sh, a, y0, p00);
            nv12_px(nv12, sw, sh, b, y0, p01);
            nv12_px(nv12, sw, sh, a, y1, p10);
            nv12_px(nv12, sw, sh, b, y1, p11);
            for (int c = 0; c < 3; ++c) {
                const int top = p00[c] * (256 - wx) + p01[c] * wx;
                const int bot = p10[c] * (256 - wx) + p11[c] * wx;
                d[c] = uint8_t((top * (256 - wy) + bot * wy + (1 << 15)) >> 16);
            }
        }
    }
}

// Halve (2x2 box) while the image is at least twice the target, so big downscales do not alias.
static void shrink_to(std::vector<uint8_t>& rgb, int& w, int& h, int dw, int dh) {
    while (w >= 2 * dw && h >= 2 * dh && w >= 2 && h >= 2) {
        const int nw = w / 2, nh = h / 2;
        std::vector<uint8_t> o(size_t(nw) * nh * 3);
        for (int y = 0; y < nh; ++y) {
            const uint8_t* r0 = rgb.data() + size_t(2 * y) * w * 3;
            const uint8_t* r1 = r0 + size_t(w) * 3;
            uint8_t* d = o.data() + size_t(y) * nw * 3;
            for (int x = 0; x < nw; ++x, r0 += 6, r1 += 6, d += 3)
                for (int c = 0; c < 3; ++c) d[c] = uint8_t((r0[c] + r0[c + 3] + r1[c] + r1[c + 3] + 2) >> 2);
        }
        rgb.swap(o);
        w = nw;
        h = nh;
    }
    if (w != dw || h != dh) {
        std::vector<uint8_t> o(size_t(dw) * dh * 3);
        resize_rgb(rgb.data(), w, h, o.data(), dw * 3, dw, dh);
        rgb.swap(o);
        w = dw;
        h = dh;
    }
}

void resize_rgb_aa(const uint8_t* src, int sw, int sh, uint8_t* dst, int dst_stride, int dw, int dh) {
    if (sw < 2 * dw || sh < 2 * dh) { resize_rgb(src, sw, sh, dst, dst_stride, dw, dh); return; }
    std::vector<uint8_t> t(src, src + size_t(sw) * sh * 3);
    int w = sw, h = sh;
    shrink_to(t, w, h, dw, dh);
    for (int y = 0; y < dh; ++y) std::memcpy(dst + size_t(y) * dst_stride, t.data() + size_t(y) * dw * 3, size_t(dw) * 3);
}

// ------------------------------------------------------------------ alignment
void similarity_fit(const float* src, const float* dst, int n, float M[6]) {
    double sx = 0, sy = 0, dx = 0, dy = 0;
    for (int i = 0; i < n; ++i) { sx += src[2 * i]; sy += src[2 * i + 1]; dx += dst[2 * i]; dy += dst[2 * i + 1]; }
    sx /= n; sy /= n; dx /= n; dy /= n;
    double num_a = 0, num_b = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        const double px = src[2 * i] - sx, py = src[2 * i + 1] - sy;
        const double qx = dst[2 * i] - dx, qy = dst[2 * i + 1] - dy;
        num_a += px * qx + py * qy;
        num_b += px * qy - py * qx;
        den += px * px + py * py;
    }
    const double a = den > 0 ? num_a / den : 1.0, b = den > 0 ? num_b / den : 0.0;
    M[0] = float(a); M[1] = float(-b); M[2] = float(dx - (a * sx - b * sy));
    M[3] = float(b); M[4] = float(a);  M[5] = float(dy - (b * sx + a * sy));
}

void warp_similarity_rgb(const uint8_t* src, int sw, int sh, float ox, float oy, const float M[6], uint8_t* dst,
                         int dw, int dh) {
    // inverse of [a -b; b a]: 1/(a^2+b^2) [a b; -b a]
    const float a = M[0], b = M[3], tx = M[2], ty = M[5];
    const float k = 1.f / std::max(1e-12f, a * a + b * b);
    for (int v = 0; v < dh; ++v)
        for (int u = 0; u < dw; ++u) {
            const float ux = u - tx, vy = v - ty;
            const float x = k * (a * ux + b * vy) - ox, y = k * (-b * ux + a * vy) - oy;
            uint8_t* d = dst + (size_t(v) * dw + u) * 3;
            const int x0 = int(std::floor(x)), y0 = int(std::floor(y));
            const float fx = x - x0, fy = y - y0;
            float acc[3] = {0, 0, 0};
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 2; ++i) {
                    const int xi = x0 + i, yj = y0 + j;
                    if (xi < 0 || yj < 0 || xi >= sw || yj >= sh) continue;  // black border
                    const float w = (i ? fx : 1 - fx) * (j ? fy : 1 - fy);
                    const uint8_t* s = src + (size_t(yj) * sw + xi) * 3;
                    for (int c = 0; c < 3; ++c) acc[c] += w * s[c];
                }
            for (int c = 0; c < 3; ++c) d[c] = uint8_t(std::clamp(int(acc[c] + 0.5f), 0, 255));
        }
}

// ------------------------------------------------------------------ loading
static bool read_file(const std::string& path, std::vector<uint8_t>& data, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "file not found: " + path; return false; }
    uint8_t buf[65536];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        data.insert(data.end(), buf, buf + n);
        if (data.size() > (64u << 20)) { std::fclose(f); err = "image too large"; return false; }
    }
    std::fclose(f);
    return true;
}

// EXIF orientation (1..8) of a JPEG, 1 if absent.
static int exif_orientation(const std::vector<uint8_t>& d) {
    size_t i = 2;
    while (i + 4 <= d.size() && d[i] == 0xFF) {
        const int marker = d[i + 1];
        const size_t len = (size_t(d[i + 2]) << 8) | d[i + 3];
        if (marker == 0xDA || len < 2) break;  // start of scan
        if (marker == 0xE1 && len >= 16 && i + 2 + len <= d.size() && std::memcmp(&d[i + 4], "Exif\0\0", 6) == 0) {
            const uint8_t* t = &d[i + 10];
            const size_t tl = len - 8;
            const bool le = t[0] == 'I';
            auto u16 = [&](size_t o) -> unsigned { return o + 2 > tl ? 0 : le ? t[o] | (t[o + 1] << 8) : (t[o] << 8) | t[o + 1]; };
            auto u32 = [&](size_t o) -> size_t {
                if (o + 4 > tl) return 0;
                return le ? size_t(t[o]) | (size_t(t[o + 1]) << 8) | (size_t(t[o + 2]) << 16) | (size_t(t[o + 3]) << 24)
                          : (size_t(t[o]) << 24) | (size_t(t[o + 1]) << 16) | (size_t(t[o + 2]) << 8) | size_t(t[o + 3]);
            };
            const size_t ifd = u32(4);
            const unsigned n = u16(ifd);
            for (unsigned k = 0; k < n; ++k) {
                const size_t e = ifd + 2 + 12 * size_t(k);
                if (e + 12 > tl) break;
                if (u16(e) == 0x0112) {
                    const unsigned v = u16(e + 8);
                    return (v >= 1 && v <= 8) ? int(v) : 1;
                }
            }
            return 1;
        }
        i += 2 + len;
    }
    return 1;
}

static void apply_orientation(std::vector<uint8_t>& rgb, int& w, int& h, int o) {
    if (o <= 1 || o > 8) return;
    const bool swap = o >= 5;
    const int W = w, H = h, nw = swap ? H : W, nh = swap ? W : H;
    std::vector<uint8_t> out(rgb.size());
    for (int y = 0; y < nh; ++y)
        for (int x = 0; x < nw; ++x) {
            int sx = x, sy = y;
            switch (o) {
                case 2: sx = W - 1 - x; break;
                case 3: sx = W - 1 - x; sy = H - 1 - y; break;
                case 4: sy = H - 1 - y; break;
                case 5: sx = y; sy = x; break;
                case 6: sx = y; sy = H - 1 - x; break;
                case 7: sx = W - 1 - y; sy = H - 1 - x; break;
                case 8: sx = W - 1 - y; sy = x; break;
            }
            std::memcpy(&out[(size_t(y) * nw + x) * 3], &rgb[(size_t(sy) * W + sx) * 3], 3);
        }
    rgb.swap(out);
    w = nw;
    h = nh;
}

#ifdef AIBOX_HAVE_LIBJPEG
struct JpegErr {
    jpeg_error_mgr mgr;
    std::jmp_buf jb;
    char msg[JMSG_LENGTH_MAX];
};
static void jpeg_fail(j_common_ptr ci) {
    JpegErr* e = reinterpret_cast<JpegErr*>(ci->err);
    (*ci->err->format_message)(ci, e->msg);
    std::longjmp(e->jb, 1);
}

static bool decode_jpeg(const std::vector<uint8_t>& data, int max_side, std::vector<uint8_t>& rgb, int& w, int& h,
                        std::string& err) {
    jpeg_decompress_struct ci;
    JpegErr je;
    ci.err = jpeg_std_error(&je.mgr);
    je.mgr.error_exit = jpeg_fail;
    je.msg[0] = 0;
    if (setjmp(je.jb)) {
        jpeg_destroy_decompress(&ci);
        err = std::string("jpeg: ") + je.msg;
        return false;
    }
    jpeg_create_decompress(&ci);
    jpeg_mem_src(&ci, const_cast<unsigned char*>(data.data()), (unsigned long)data.size());
    jpeg_read_header(&ci, TRUE);
    ci.out_color_space = JCS_RGB;
    // DCT-domain downscale (1/2, 1/4, 1/8) as long as the result stays >= max_side
    const unsigned big = std::max(ci.image_width, ci.image_height);
    unsigned den = 1;
    while (den < 8 && big / (den * 2) >= unsigned(max_side)) den *= 2;
    ci.scale_num = 1;
    ci.scale_denom = den;
    jpeg_start_decompress(&ci);
    w = int(ci.output_width);
    h = int(ci.output_height);
    if (ci.output_components != 3) {
        jpeg_destroy_decompress(&ci);
        err = "jpeg: unsupported components";
        return false;
    }
    rgb.resize(size_t(w) * h * 3);
    while (ci.output_scanline < ci.output_height) {
        JSAMPROW row = rgb.data() + size_t(ci.output_scanline) * w * 3;
        jpeg_read_scanlines(&ci, &row, 1);
    }
    jpeg_finish_decompress(&ci);
    jpeg_destroy_decompress(&ci);
    return true;
}
#endif

// ffmpeg -i file:<path> -> one PPM frame on stdout (PNG, WebP, BMP, ... and JPEG without libjpeg)
static bool decode_ffmpeg(const std::string& path, std::vector<uint8_t>& rgb, int& w, int& h, std::string& err) {
    int p[2];
    if (pipe(p) != 0) { err = "pipe failed"; return false; }
    const std::string in = "file:" + path;
    const pid_t pid = fork();
    if (pid == 0) {
        setsid();
        dup2(p[1], STDOUT_FILENO);
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) { dup2(devnull, STDIN_FILENO); dup2(devnull, STDERR_FILENO); close(devnull); }
        close(p[0]);
        close(p[1]);
        execlp("ffmpeg", "ffmpeg", "-v", "error", "-nostdin", "-i", in.c_str(), "-frames:v", "1", "-f", "image2pipe",
               "-c:v", "ppm", "-pix_fmt", "rgb24", "-", (char*)nullptr);
        _exit(127);
    }
    close(p[1]);
    if (pid < 0) { close(p[0]); err = "fork failed"; return false; }
    std::vector<uint8_t> out;
    const double deadline = mono_ms() + 10000;
    uint8_t buf[65536];
    for (;;) {
        pollfd pf{p[0], POLLIN, 0};
        const int left = int(deadline - mono_ms());
        if (left <= 0 || poll(&pf, 1, left) <= 0) { kill(-pid, SIGKILL); err = "ffmpeg timeout"; break; }
        const ssize_t r = ::read(p[0], buf, sizeof buf);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        out.insert(out.end(), buf, buf + r);
        if (out.size() > (256u << 20)) { kill(-pid, SIGKILL); err = "image too large"; break; }
    }
    close(p[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!err.empty()) return false;
    // P6\n<w> <h>\n255\n<data>
    int fields[3] = {0, 0, 0}, nf = 0;
    size_t i = 2;
    if (out.size() < 2 || out[0] != 'P' || out[1] != '6') { err = "image decode failed"; return false; }
    while (nf < 3 && i < out.size()) {
        while (i < out.size() && std::isspace(out[i])) ++i;
        int v = 0;
        bool any = false;
        while (i < out.size() && std::isdigit(out[i])) { v = v * 10 + (out[i++] - '0'); any = true; if (v > 100000) break; }
        if (!any) { err = "bad ppm"; return false; }
        fields[nf++] = v;
    }
    ++i;  // single whitespace after maxval
    w = fields[0];
    h = fields[1];
    const size_t need = size_t(w) * h * 3;
    if (w <= 0 || h <= 0 || fields[2] != 255 || out.size() < i + need) { err = "bad ppm"; return false; }
    rgb.assign(out.begin() + long(i), out.begin() + long(i + need));
    return true;
}

bool load_image_rgb(const std::string& path, int max_side, std::vector<uint8_t>& rgb, int& w, int& h,
                    std::string& err) {
    std::vector<uint8_t> data;
    if (!read_file(path, data, err)) return false;
    const bool jpeg = data.size() > 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
    bool ok = false, libjpeg = false;
#ifdef AIBOX_HAVE_LIBJPEG
    if (jpeg) ok = libjpeg = decode_jpeg(data, max_side, rgb, w, h, err);
    else
#endif
        ok = decode_ffmpeg(path, rgb, w, h, err);
    if (!ok) { if (err.empty()) err = "image decode failed"; return false; }
    if (libjpeg) apply_orientation(rgb, w, h, exif_orientation(data));  // phone photos (ffmpeg may rotate itself)
    (void)jpeg;
    if (std::max(w, h) > max_side) {
        const double s = double(max_side) / std::max(w, h);
        shrink_to(rgb, w, h, std::max(1, int(std::lround(w * s))), std::max(1, int(std::lround(h * s))));
    }
    return true;
}

}  // namespace aibox
