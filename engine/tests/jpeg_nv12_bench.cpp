// Snapshot JPEG cost of one NV12 frame: NV12 -> RGB + write_jpeg (old path), write_jpeg_nv12 (raw YCbCr into
// libjpeg), MppJpeg (RK3588 VEPU jpege) with a copy, and MppJpeg reading a dma-buf frame by fd (as the engine's frame
// pool). Built ad hoc on the box (needs only the JPEG helpers of snapshot.cpp; the Snapshotter's references stay
// unresolved):
//   g++ -O3 -march=armv8.2-a+dotprod -DAIBOX_HAVE_LIBJPEG -DAIBOX_HAVE_MPP -Isrc -Ithird_party \
//       tests/jpeg_nv12_bench.cpp src/snapshot.cpp src/image.cpp src/mppjpeg.cpp src/dmabuf.cpp -ljpeg \
//       -lrockchip_mpp -lpthread -Wl,--unresolved-symbols=ignore-all -o jpeg_nv12_bench
//   ffmpeg -rtsp_transport tcp -i rtsp://.../ve2 -frames:v 1 -pix_fmt nv12 -f rawvideo f.nv12
//   taskset -c 4 ./jpeg_nv12_bench f.nv12 2688 1520 [quality 85] [iterations 20]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <linux/dma-buf.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <vector>

#include "dmabuf.hpp"
#include "image.hpp"
#include "mppjpeg.hpp"
#include "snapshot.hpp"

using namespace aibox;

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static long fsize(const std::string& p) {
    struct stat st;
    return stat(p.c_str(), &st) == 0 ? long(st.st_size) : -1;
}

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "jpeg_nv12_bench FILE.nv12 W H [quality] [iterations]\n"); return 2; }
    const int w = std::atoi(argv[2]), h = std::atoi(argv[3]);
    const int q = argc > 4 ? std::atoi(argv[4]) : 85, n = argc > 5 ? std::atoi(argv[5]) : 20;
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<uint8_t> nv((std::istreambuf_iterator<char>(f)), {});
    if (nv.size() < nv12_bytes(w, h)) { std::fprintf(stderr, "short file\n"); return 1; }
    std::string err;
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    double t0 = now_ms();
    for (int i = 0; i < n; ++i) {
        nv12_to_rgb(nv.data(), w, h, 0, 0, w, h, rgb.data(), w * 3);
        write_jpeg("/tmp/jb_rgb.jpg", rgb.data(), w, h, q, err);
    }
    const double a = (now_ms() - t0) / n;
    t0 = now_ms();
    for (int i = 0; i < n; ++i) write_jpeg_nv12("/tmp/jb_nv12.jpg", nv.data(), w, h, q, err);
    const double b = (now_ms() - t0) / n;

    MppJpeg hw;
    std::string jpg;
    bool hok = hw.encode_nv12(nv.data(), w, h, q, jpg, err);  // opens the session
    t0 = now_ms();
    for (int i = 0; i < n && hok; ++i) hok = hw.encode_nv12(nv.data(), w, h, q, jpg, err);
    const double c = (now_ms() - t0) / n;
    if (hok) {
        std::FILE* o = std::fopen("/tmp/jb_mpp.jpg", "wb");
        if (o) { std::fwrite(jpg.data(), 1, jpg.size(), o); std::fclose(o); }
    }

    // the frame in a dma-buf: CPU write + cache clean (the engine's RGA write needs none), then read by fd
    double d = -1;
    std::string jfd, derr;
    auto db = DmaBuf::alloc(nv12_bytes(w, h) + size_t(w) * 16, derr);
    if (db) {
        dma_buf_sync sy{};
        sy.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE;
        ioctl(db->fd, DMA_BUF_IOCTL_SYNC, &sy);
        std::copy(nv.begin(), nv.begin() + long(nv12_bytes(w, h)), db->p);
        sy.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE;
        ioctl(db->fd, DMA_BUF_IOCTL_SYNC, &sy);
        bool fok = hw.encode_nv12_fd(db->fd, db->size, w, h, q, jfd, derr);
        t0 = now_ms();
        for (int i = 0; i < n && fok; ++i) fok = hw.encode_nv12_fd(db->fd, db->size, w, h, q, jfd, derr);
        if (fok) d = (now_ms() - t0) / n;
        if (fok && jfd != jpg) std::printf("note: dma-buf JPEG differs from the copied one (%zu vs %zu B)\n", jfd.size(), jpg.size());
    }
    std::printf("%dx%d q%d: NV12->RGB + write_jpeg %.1f ms (%ld B) | write_jpeg_nv12 %.1f ms (%ld B) | "
                "MppJpeg copy %s %.1f ms (%zu B) | MppJpeg dma-buf %s %.1f ms\n",
                w, h, q, a, fsize("/tmp/jb_rgb.jpg"), b, fsize("/tmp/jb_nv12.jpg"), hok ? "ok" : err.c_str(), c,
                jpg.size(), d >= 0 ? "ok" : derr.c_str(), d);
    return 0;
}
