#include "snapshot.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "image.hpp"
#include "mppjpeg.hpp"

#ifdef AIBOX_HAVE_LIBJPEG
#include <jpeglib.h>
#else
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "../third_party/stb_image_write.h"
#pragma GCC diagnostic pop
#endif

namespace aibox {

#ifdef AIBOX_HAVE_LIBJPEG
bool write_jpeg(const std::string& path, const uint8_t* rgb, int w, int h, int quality, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot open " + path; return false; }
    jpeg_compress_struct ci;
    jpeg_error_mgr jerr;
    ci.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&ci);
    jpeg_stdio_dest(&ci, f);
    ci.image_width = JDIMENSION(w);
    ci.image_height = JDIMENSION(h);
    ci.input_components = 3;
    ci.in_color_space = JCS_RGB;
    jpeg_set_defaults(&ci);
    jpeg_set_quality(&ci, quality, TRUE);
    ci.dct_method = JDCT_IFAST;
    jpeg_start_compress(&ci, TRUE);
    while (ci.next_scanline < ci.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(rgb + size_t(ci.next_scanline) * w * 3);
        jpeg_write_scanlines(&ci, &row, 1);
    }
    jpeg_finish_compress(&ci);
    jpeg_destroy_compress(&ci);
    const bool ok = std::ferror(f) == 0;
    if (std::fclose(f) != 0 || !ok) { err = "write failed " + path; return false; }
    return true;
}
// NV12 straight into the encoder (JPEG is YCbCr 4:2:0 itself): no RGB pass and no colour conversion / chroma
// downsampling in libjpeg. Needs w % 16 == 0 and h even (NV12 frames, Camera::nv12_now); rows past h repeat the last.
// RK3588 2688x1520: see docs/PI5_PORT.md (2026-11-24) for the time against NV12 -> RGB + write_jpeg.
bool write_jpeg_nv12(const std::string& path, const uint8_t* nv12, int w, int h, int quality, std::string& err) {
    if (!nv12 || w <= 0 || h <= 0 || w % 16 || h % 2) { err = "bad NV12 size"; return false; }
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot open " + path; return false; }
    jpeg_compress_struct ci;
    jpeg_error_mgr jerr;
    ci.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&ci);
    jpeg_stdio_dest(&ci, f);
    ci.image_width = JDIMENSION(w);
    ci.image_height = JDIMENSION(h);
    ci.input_components = 3;
    ci.in_color_space = JCS_YCbCr;
    jpeg_set_defaults(&ci);
    jpeg_set_colorspace(&ci, JCS_YCbCr);
    jpeg_set_quality(&ci, quality, TRUE);
    ci.dct_method = JDCT_IFAST;
    ci.raw_data_in = TRUE;
    ci.comp_info[0].h_samp_factor = 2; ci.comp_info[0].v_samp_factor = 2;
    ci.comp_info[1].h_samp_factor = 1; ci.comp_info[1].v_samp_factor = 1;
    ci.comp_info[2].h_samp_factor = 1; ci.comp_info[2].v_samp_factor = 1;
    jpeg_start_compress(&ci, TRUE);
    const int cw = w / 2, ch = h / 2;
    const uint8_t* uvp = nv12 + size_t(w) * h;
    std::vector<uint8_t> cb(size_t(cw) * 8), cr(size_t(cw) * 8);
    JSAMPROW yr[16], ur[8], vr[8];
    JSAMPARRAY planes[3] = {yr, ur, vr};
    for (int y = 0; y < h; y += 16) {  // one MCU row: 16 luma rows, 8 chroma rows
        for (int k = 0; k < 16; ++k) yr[k] = const_cast<JSAMPROW>(nv12 + size_t(std::min(y + k, h - 1)) * w);
        for (int k = 0; k < 8; ++k) {
            const uint8_t* s = uvp + size_t(std::min(y / 2 + k, ch - 1)) * w;
            uint8_t* u = cb.data() + size_t(k) * cw;
            uint8_t* v = cr.data() + size_t(k) * cw;
            for (int x = 0; x < cw; ++x) { u[x] = s[2 * x]; v[x] = s[2 * x + 1]; }
            ur[k] = u;
            vr[k] = v;
        }
        jpeg_write_raw_data(&ci, planes, 16);
    }
    jpeg_finish_compress(&ci);
    jpeg_destroy_compress(&ci);
    const bool ok = std::ferror(f) == 0;
    if (std::fclose(f) != 0 || !ok) { err = "write failed " + path; return false; }
    return true;
}
bool encode_jpeg(const uint8_t* rgb, int w, int h, int quality, std::string& out) {
    if (!rgb || w <= 0 || h <= 0) return false;
    jpeg_compress_struct ci;
    jpeg_error_mgr jerr;
    ci.err = jpeg_std_error(&jerr);
    jpeg_create_compress(&ci);
    unsigned char* buf = nullptr;
    unsigned long len = 0;
    jpeg_mem_dest(&ci, &buf, &len);
    ci.image_width = JDIMENSION(w);
    ci.image_height = JDIMENSION(h);
    ci.input_components = 3;
    ci.in_color_space = JCS_RGB;
    jpeg_set_defaults(&ci);
    jpeg_set_quality(&ci, quality, TRUE);
    jpeg_start_compress(&ci, TRUE);
    while (ci.next_scanline < ci.image_height) {
        JSAMPROW row = const_cast<JSAMPROW>(rgb + size_t(ci.next_scanline) * w * 3);
        jpeg_write_scanlines(&ci, &row, 1);
    }
    jpeg_finish_compress(&ci);
    jpeg_destroy_compress(&ci);
    if (!buf) return false;
    out.assign(reinterpret_cast<const char*>(buf), size_t(len));
    std::free(buf);
    return len > 0;
}
#else
static void stb_append(void* ctx, void* data, int size) {
    static_cast<std::string*>(ctx)->append(static_cast<const char*>(data), size_t(size));
}
bool encode_jpeg(const uint8_t* rgb, int w, int h, int quality, std::string& out) {
    if (!rgb || w <= 0 || h <= 0) return false;
    out.clear();
    return stbi_write_jpg_to_func(stb_append, &out, w, h, 3, rgb, quality) != 0 && !out.empty();
}
static void stb_write(void* ctx, void* data, int size) {
    if (std::fwrite(data, 1, size_t(size), static_cast<FILE*>(ctx)) != size_t(size)) std::clearerr(static_cast<FILE*>(ctx));
}
bool write_jpeg(const std::string& path, const uint8_t* rgb, int w, int h, int quality, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { err = "cannot open " + path; return false; }
    const int ok = stbi_write_jpg_to_func(stb_write, f, w, h, 3, rgb, quality);
    if (std::fclose(f) != 0 || !ok) { err = "write failed " + path; return false; }
    return true;
}
bool write_jpeg_nv12(const std::string& path, const uint8_t* nv12, int w, int h, int quality, std::string& err) {
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    nv12_to_rgb(nv12, w, h, 0, 0, w, h, rgb.data(), w * 3);
    return write_jpeg(path, rgb.data(), w, h, quality, err);
}
#endif

static std::string safe_name(const std::string& s) {
    std::string r;
    for (char c : s) r += (std::isalnum((unsigned char)c) || c == '-' || c == '_' || c == '.') ? c : '_';
    if (r.empty() || r[0] == '.') r = "_" + r;
    return r.substr(0, 200);
}

// 2 threads: a burst of snap requests (3 track shots per vehicle + event images on a busy road) is not served a
// frame later than asked for while another frame is encoding
static constexpr int kThreads = 2;

Snapshotter::Snapshotter(const Options& o) : o_(o) {
    for (int i = 0; i < kThreads; ++i) th_.emplace_back([this] { loop(); });
}

Snapshotter::~Snapshotter() {
    { std::lock_guard<std::mutex> g(mu_); stop_ = true; }
    cv_.notify_all();
    for (auto& t : th_) t.join();
}

void Snapshotter::request(std::shared_ptr<Camera> cam, const std::string& cam_id, const std::string& req) {
    { std::lock_guard<std::mutex> g(mu_); q_.push_back({std::move(cam), cam_id, req}); }
    cv_.notify_one();
}

void Snapshotter::loop() {
    MppJpeg hw;  // this thread's hardware encoder (NV12 frames); libjpeg when it is not available
    for (;;) {
        Req r;
        {
            std::unique_lock<std::mutex> g(mu_);
            cv_.wait(g, [&] { return stop_ || !q_.empty(); });
            if (q_.empty()) return;
            r = std::move(q_.front());
            q_.pop_front();
        }
        const std::string path = o_.snap_dir + "/" + safe_name(r.req) + ".jpg";
        json out = {{"t", "snap"}, {"req", r.req}, {"cam", r.cam_id}, {"path", path}, {"ok", false}};
        FramePtr fr = r.cam ? r.cam->latest_frame() : nullptr;
        if (!r.cam) out["error"] = "unknown camera";
        else if (!fr) out["error"] = "no frame yet";
        else {
            std::string err;
            const std::string tmp = path + ".tmp";
            mkdir(o_.snap_dir.c_str(), 0755);
            const int w = r.cam->sw, h = r.cam->sh;
            std::vector<uint8_t> rgb_tmp;
            bool wrote = false;
            std::string jpg;
            // dma-buf frame: the encoder reads it by fd (no copy); else a copy into the encoder's buffer
            const bool hw_ok = fr->nv12 &&
                ((fr->dma && hw.encode_nv12_fd(fr->dma->fd, fr->dma->size, w, h, o_.jpeg_quality, jpg, err)) ||
                 hw.encode_nv12(fr->px(), w, h, o_.jpeg_quality, jpg, err));
            if (hw_ok) {
                FILE* f = std::fopen(tmp.c_str(), "wb");
                wrote = f && std::fwrite(jpg.data(), 1, jpg.size(), f) == jpg.size();
                if (f && std::fclose(f) != 0) wrote = false;
                if (!wrote) err = "write failed " + tmp;
            } else {
                err.clear();
                wrote = fr->nv12 && w % 16 == 0 && h % 2 == 0
                            ? write_jpeg_nv12(tmp, fr->px(), w, h, o_.jpeg_quality, err)
                            : write_jpeg(tmp, fr->rgb(w, h, rgb_tmp), w, h, o_.jpeg_quality, err);
            }
            if (wrote && std::rename(tmp.c_str(), path.c_str()) == 0) {
                out["ok"] = true;
                out["ts"] = fr->t_epoch;
                out["w"] = r.cam->sw;
                out["h"] = r.cam->sh;
            } else {
                unlink(tmp.c_str());
                out["error"] = err.empty() ? "rename failed" : err;
            }
        }
        emit(out);
    }
}

}  // namespace aibox
