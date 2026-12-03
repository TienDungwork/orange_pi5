// On the box: vehicle crops (image files) through the engine's own plate_kpt path exactly as crop.cpp runs it
// (letterbox pad 114 -> NpuNet (NpuKind::Pose) -> plate_kpt_locate -> warp_quad_rgb -> plate_ocr decode +
// plate_assemble), plus NPU latency on one core (slot 0 = core 0, one context) for plate_kpt and, if given, the
// plate_det graph it replaces. Writes the warped plate of each crop as <crop>.plate.ppm.
//   g++ -O2 -std=c++17 -DAIBOX_HAVE_LIBJPEG -Isrc -Ithird_party tests/plate_kpt_check.cpp src/npu.cpp src/image.cpp \
//       src/models/plate.cpp src/models/face.cpp src/models/model.cpp -lrknnrt -ljpeg -lpthread -o plate_kpt_check
//   ./plate_kpt_check kpt_320.rknn digit_256.rknn [--det plate_512.rknn] [--runs 200] crop1.jpg [crop2.jpg ...]
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "image.hpp"
#include "models/face.hpp"
#include "models/plate.hpp"

namespace aibox {  // engine globals the linked sources expect (main.cpp is not linked)
static Options g_o;
const Options& opts() { return g_o; }
std::atomic<bool> g_stop{false};
void emit(const json&) {}
void logf(const char*, const char* f, ...) { (void)f; }
}  // namespace aibox

using namespace aibox;

// crop_dispatch's plate packing: letterbox (pad 114) into in_w x in_h, through the graph's input LUT
static Letterbox pack(const NpuGraph& g, const std::vector<uint8_t>& img, int iw, int ih, int in_w, int in_h,
                      std::vector<uint8_t>& in) {
    InputLut lut;
    make_lut(g, 1.f / 255.f, 0.f, lut);
    std::vector<uint8_t> canvas(size_t(in_w) * in_h * 3, 114);
    const Letterbox lb = make_letterbox(iw, ih, in_w, in_h);
    resize_rgb(img.data(), iw, ih, canvas.data() + (size_t(lb.py) * in_w + lb.px) * 3, in_w * 3, lb.cw, lb.ch);
    in.assign(g.in_size, 0);
    pack_embedding_input(lut, canvas.data(), in_w, in_h, false, in.data(), 0);
    return lb;
}

// ms per run with `ctxs` contexts on core 0 at once (slots 0 and 3 are both core 0: k % 3), one thread each:
// ctxs 1 = latency, ctxs 2 = core-ms per crop as the engine runs crops (2 contexts per core)
static double bench(NpuNet& net, NpuGraph& g, const std::vector<uint8_t>& in, int runs, int ctxs) {
    auto loop = [&](int slot, int n) {
        std::vector<uint8_t> out(g.out_size);
        for (int i = 0; i < n; ++i) { net.run(g, slot, in.data()); net.fetch(g, slot, out.data()); }
    };
    loop(0, 5);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int c = 0; c < ctxs; ++c) th.emplace_back(loop, 3 * c, runs);
    for (auto& t : th) t.join();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (runs * ctxs);
}

static void write_ppm(const std::string& path, const std::vector<uint8_t>& rgb, int w, int h) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return;
    std::fprintf(f, "P6\n%d %d\n255\n", w, h);
    std::fwrite(rgb.data(), 1, rgb.size(), f);
    std::fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::printf("usage: plate_kpt_check kpt.rknn digit.rknn [--det plate_512.rknn] [--runs N] crop.jpg...\n");
        return 1;
    }
    std::string det_path;
    int runs = 200;
    std::vector<std::string> crops;
    for (int a = 3; a < argc; ++a) {
        const std::string s = argv[a];
        if (s == "--det" && a + 1 < argc) det_path = argv[++a];
        else if (s == "--runs" && a + 1 < argc) runs = std::max(1, std::atoi(argv[++a]));
        else crops.push_back(s);
    }
    std::string err;
    if (!npu_init(err)) { std::printf("npu_init: %s\n", err.c_str()); return 1; }
    auto kpt = NpuNet::load({{1, argv[1]}}, 320, 320, 12, err, NpuKind::Pose, 1);
    if (!kpt) { std::printf("load kpt: %s\n", err.c_str()); return 1; }
    auto ocr = NpuNet::load({{1, argv[2]}}, 256, 256, 36, err, NpuKind::Yolo, 1);
    if (!ocr) { std::printf("load digit: %s\n", err.c_str()); return 1; }
    NpuGraph &gk = kpt->pick(1), &go = ocr->pick(1);
    KptPlate dummy;
    {
        std::vector<uint8_t> z(gk.out_size, 0);
        if (!plate_kpt_decode(gk, z.data(), 0, 320, 320, nullptr, dummy)) {
            std::printf("kpt outputs are not 3 x [box 64, conf 1, kpt 12]\n");
            return 1;
        }
    }
    std::vector<uint8_t> in, out(gk.out_size), oin, oout(go.out_size);
    int found = 0, read = 0;
    for (auto& path : crops) {
        std::vector<uint8_t> img;
        int iw = 0, ih = 0;
        if (!load_image_rgb(path, 4096, img, iw, ih, err)) { std::printf("%s: %s\n", path.c_str(), err.c_str()); continue; }
        const Letterbox lb = pack(gk, img, iw, ih, 320, 320, in);
        kpt->run(gk, 0, in.data());
        kpt->fetch(gk, 0, out.data());
        KptLocated p;
        const bool ok = plate_kpt_locate(gk, out.data(), 0, 320, 320, lb, iw, ih, 0.5f, 0.5f, true, p);
        KptPlate raw;  // the best cell without the ROI, for reference
        plate_kpt_decode(gk, out.data(), 0, 320, 320, nullptr, raw);
        std::printf("%s %dx%d: raw conf %.3f |", path.c_str(), iw, ih, raw.conf);
        if (!ok) { std::printf(" no plate (conf / ROI / border)\n"); continue; }
        ++found;
        std::printf(" conf %.3f box [%d,%d,%d,%d] vis_min %.2f quad", p.conf, p.x1, p.y1, p.x2, p.y2, p.vmin);
        for (float v : p.q) std::printf(" %.1f", v);
        if (p.x2 - p.x1 < 16 || p.y2 - p.y1 < 8) { std::printf(" | too small\n"); continue; }
        std::vector<uint8_t> plate;
        int pw = p.x2 - p.x1, ph = p.y2 - p.y1;
        if (p.warp && warp_quad_rgb(img.data(), iw, ih, p.q, p.w, p.h, plate)) {
            pw = p.w;
            ph = p.h;
            std::printf(" | warped %dx%d", pw, ph);
        } else {
            copy_region_rgb(img.data(), iw, p.x1, p.y1, pw, ph, plate);
            std::printf(" | box cut %dx%d", pw, ph);
        }
        write_ppm(path + ".plate.ppm", plate, pw, ph);
        const Letterbox olb = pack(go, plate, pw, ph, 256, 256, oin);
        ocr->run(go, 0, oin.data());
        ocr->fetch(go, 0, oout.data());
        std::vector<Det> dets;
        plate_graph_decode(go, oout.data(), 0, 256, 256, 36, 0.4f, 0.45f, dets);
        for (Det& d : dets) {
            d.x1 = (d.x1 - olb.px) / olb.s; d.x2 = (d.x2 - olb.px) / olb.s;
            d.y1 = (d.y1 - olb.py) / olb.s; d.y2 = (d.y2 - olb.py) / olb.s;
        }
        const PlateText t = plate_assemble(dets);
        if (!t.text.empty()) ++read;
        std::printf(" | text \"%s\" char_conf %.3f good %d two_line %d\n", t.text.c_str(), t.char_conf, int(t.good),
                    int(t.two_line));
    }
    std::printf("crops %zu, plate found %d, text %d\n", crops.size(), found, read);
    kpt.reset();
    ocr.reset();
    auto timing = [&](const char* name, const std::string& path, int w, int nc, NpuKind kind) {
        auto net = NpuNet::load({{1, path}}, w, w, nc, err, kind, 4);
        if (!net) { std::printf("load %s: %s\n", path.c_str(), err.c_str()); return; }
        NpuGraph& g = net->pick(1);
        std::vector<uint8_t> x(g.in_size, 114);
        const double lat = bench(*net, g, x, runs, 1), core = bench(*net, g, x, runs, 2);
        std::printf("NPU core 0, %d runs: %-10s latency %.2f ms (1 context), %.2f core-ms per crop (2 contexts)\n", runs,
                    name, lat, core);
    };
    timing("plate_kpt", argv[1], 320, 12, NpuKind::Pose);
    if (!det_path.empty()) timing("plate_det", det_path, 512, 1, NpuKind::Yolo);
    timing("plate_ocr", argv[2], 256, 36, NpuKind::Yolo);
    npu_deinit();
}
