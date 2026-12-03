// yolo11_dfl_int8 decoder checks (no NPU): synthetic DFL logits with known distances -> exact boxes.
//   tests/build_fake.sh builds it as build-fake/dfl_test
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

#include "models/face.hpp"
#include "models/plate.hpp"
#include "models/yolo_det.hpp"

using namespace aibox;

namespace aibox {  // engine globals the linked sources expect (main.cpp is not linked)
static Options g_o;
const Options& opts() { return g_o; }
std::atomic<bool> g_stop{false};
void emit(const json&) {}
void logf(const char*, const char*, ...) {}
}  // namespace aibox

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

int main() {
    const int W = 640, H = 384, N = 6;
    const int A = (H / 8) * (W / 8) + (H / 16) * (W / 16) + (H / 32) * (W / 32);
    NpuOut bq{0, size_t(64) * A, 10.f, 0, 3}, cq{0, size_t(N) * A, 250.f, 128, 3};  // cls: real = (q + 128) / 250, q = -128 -> 0
    std::vector<int8_t> box(size_t(64) * A, -128), cls(size_t(N) * A, -128);
    // fix the cls quantisation helper: real = (q + zp) / scale -> q = real*scale - zp
    auto q_of = [&](float real) { return int8_t(std::max(-128L, std::min(127L, std::lround(real * cq.scale - cq.zp)))); };
    // anchor on the stride-16 grid at (gx 10, gy 5): index g0 + 5*40 + 10
    const int g0 = (H / 8) * (W / 8);
    const int a1 = g0 + 5 * (W / 16) + 10;
    const int d1[4] = {2, 3, 4, 1};
    cls[size_t(0) * A + a1] = q_of(0.9f);
    for (int k = 0; k < 4; ++k) box[size_t(k * 16 + d1[k]) * A + a1] = 127;
    // a second object of class 3 on the stride-8 grid at (gx 40, gy 20), and one below conf
    const int a2 = 20 * (W / 8) + 40;
    const int d2[4] = {5, 6, 7, 8};
    cls[size_t(3) * A + a2] = q_of(0.6f);
    for (int k = 0; k < 4; ++k) box[size_t(k * 16 + d2[k]) * A + a2] = 127;
    const int a3 = 100;
    cls[size_t(0) * A + a3] = q_of(0.1f);

    const Letterbox lb = make_letterbox(W, H, W, H);  // identity
    std::vector<Det> out;
    yolo_dfl_decode(box.data(), bq, cls.data(), cq, A, N, W, H, 0.3f, 0.45f, {}, lb, W, H, out);
    CHECK(out.size() == 2, "expected 2 boxes, got %zu", out.size());
    if (out.size() == 2) {
        const Det& b = out[0];  // highest score first
        // centre (10.5*16, 5.5*16) = (168, 88); l2 t3 r4 b1 strides
        CHECK(b.cls == 0 && std::fabs(b.score - 0.9f) < 0.01f, "cls %d score %.3f", b.cls, b.score);
        CHECK(std::fabs(b.x1 - 136) < 0.5f && std::fabs(b.y1 - 40) < 0.5f && std::fabs(b.x2 - 232) < 0.5f &&
                  std::fabs(b.y2 - 104) < 0.5f,
              "box %.2f %.2f %.2f %.2f", b.x1, b.y1, b.x2, b.y2);
        const Det& c = out[1];  // centre (324, 164); l5 t6 r7 b8 * 8
        CHECK(c.cls == 3, "cls %d", c.cls);
        CHECK(std::fabs(c.x1 - 284) < 0.5f && std::fabs(c.y1 - 116) < 0.5f && std::fabs(c.x2 - 380) < 0.5f &&
                  std::fabs(c.y2 - 228) < 0.5f,
              "box %.2f %.2f %.2f %.2f", c.x1, c.y1, c.x2, c.y2);
    }
    // class filter: only class 3 allowed
    std::vector<char> allowed(N, 0);
    allowed[3] = 1;
    yolo_dfl_decode(box.data(), bq, cls.data(), cq, A, N, W, H, 0.3f, 0.45f, allowed, lb, W, H, out);
    CHECK(out.size() == 1 && out[0].cls == 3, "filter: %zu boxes", out.size());
    // a soft distribution: bins 2 and 3 equal -> distance 2.5 strides
    std::vector<int8_t> box2 = box;
    for (int j = 0; j < 16; ++j) box2[size_t(0 * 16 + j) * A + a1] = -128;
    box2[size_t(0 * 16 + 2) * A + a1] = 100;
    box2[size_t(0 * 16 + 3) * A + a1] = 100;
    yolo_dfl_decode(box2.data(), bq, cls.data(), cq, A, N, W, H, 0.3f, 0.45f, {}, lb, W, H, out);
    CHECK(!out.empty() && std::fabs(out[0].x1 - (168 - 2.5f * 16)) < 0.5f, "soft l: x1 %.2f", out.empty() ? -1.f : out[0].x1);
    // letterbox 1280x720 -> 640x384 (scale 0.5, 12 px bars): boxes come back in decoded-frame pixels
    const Letterbox lb2 = make_letterbox(1280, 720, W, H);
    yolo_dfl_decode(box.data(), bq, cls.data(), cq, A, N, W, H, 0.3f, 0.45f, {}, lb2, 1280, 720, out);
    CHECK(!out.empty() && std::fabs(out[0].x1 - (136 - lb2.px) / lb2.s) < 1 && std::fabs(out[0].y1 - (40 - lb2.py) / lb2.s) < 1,
          "letterbox: %.1f %.1f", out.empty() ? -1.f : out[0].x1, out.empty() ? -1.f : out[0].y1);
    // uint8 cls tensor (what the CIX compiler produces): real = q / 270.47
    {
        NpuOut cu{0, size_t(N) * A, 270.467896f, 0, NT_U8};
        std::vector<uint8_t> clsu(size_t(N) * A, 0);
        clsu[size_t(0) * A + a1] = uint8_t(std::lround(0.9f * cu.scale));
        std::vector<Det> o2;
        yolo_dfl_decode(box.data(), bq, clsu.data(), cu, A, N, W, H, 0.3f, 0.45f, {}, lb, W, H, o2);
        CHECK(o2.size() == 1 && o2[0].cls == 0 && std::fabs(o2[0].score - 0.9f) < 0.01f && std::fabs(o2[0].x1 - 136) < 0.5f,
              "uint8 cls: %zu boxes", o2.size());
    }
    // yolo11_dfl_p34 (vehicle_det: P3/P4 only, 2 classes): A = 3840 + 960, an object on the last stride-16 anchor
    {
        const int Np = 2, Ap = yolo_expected_anchors(W, H, true);
        CHECK(Ap == 4800 && yolo_expected_anchors(W, H, false) == 5040, "anchors %d", Ap);
        std::vector<int8_t> bp(size_t(64) * Ap, -128), cp(size_t(Np) * Ap, -128);
        const int a = Ap - 1;  // stride-16 grid (gx 39, gy 23): centre (632, 376)
        cp[size_t(1) * Ap + a] = q_of(0.8f);
        for (int k = 0; k < 4; ++k) bp[size_t(k * 16 + 1) * Ap + a] = 127;  // 1 stride each side
        NpuOut cqp{0, size_t(Np) * Ap, 250.f, 128, 3};
        std::vector<Det> op;
        yolo_dfl_decode(bp.data(), bq, cp.data(), cqp, Ap, Np, W, H, 0.3f, 0.45f, {}, lb, W, H, op);
        CHECK(op.size() == 1 && op[0].cls == 1 && std::fabs(op[0].x1 - 616) < 0.5f && std::fabs(op[0].y1 - 360) < 0.5f &&
                  std::fabs(op[0].x2 - 640) < 0.5f && std::fabs(op[0].y2 - 384) < 0.5f,
              "p34: %zu boxes %.1f %.1f %.1f %.1f", op.size(), op.empty() ? -1.f : op[0].x1, op.empty() ? -1.f : op[0].y1,
              op.empty() ? -1.f : op[0].x2, op.empty() ? -1.f : op[0].y2);
    }
    // the level of a 0.5 score (q 135 at scale 270.468 -> 0.4991) must pass conf 0.5 and decode to >= 0.5
    {
        NpuOut cu{0, size_t(N) * A, 270.467896f, 0, NT_U8};
        std::vector<uint8_t> clsu(size_t(N) * A, 0);
        clsu[size_t(0) * A + a1] = 135;
        std::vector<Det> o3;
        yolo_dfl_decode(box.data(), bq, clsu.data(), cu, A, N, W, H, 0.5f, 0.45f, {}, lb, W, H, o3);
        CHECK(o3.size() == 1 && o3[0].score >= 0.5f, "0.5 level: %zu boxes score %.4f", o3.size(), o3.empty() ? 0.f : o3[0].score);
        clsu[size_t(0) * A + a1] = 134;  // 0.4954 + half step = 0.4973: below conf 0.5
        yolo_dfl_decode(box.data(), bq, clsu.data(), cu, A, N, W, H, 0.5f, 0.45f, {}, lb, W, H, o3);
        CHECK(o3.empty(), "level below 0.5 kept");
    }
    // yolov8_face_dfl (320 input, A = 2100): box s8 + score u8 + raw kps s8, real scales/zps of the delivered graphs
    {
        const int FW = 320, FA = 40 * 40 + 20 * 20 + 10 * 10;
        NpuGraph fg;
        fg.batch = 1;
        fg.outs = {{0, size_t(64) * FA, 13.384347f, 50, NT_S8}, {size_t(64) * FA, size_t(FA), 293.538635f, 0, NT_U8},
                   {size_t(65) * FA, size_t(15) * FA, 63.2374954f, 22, NT_S8}};
        fg.out_size = size_t(80) * FA;
        std::vector<uint8_t> o(fg.out_size, 0);
        int8_t* fb = reinterpret_cast<int8_t*>(o.data());
        for (size_t k = 0; k < size_t(64) * FA; ++k) fb[k] = -128;
        int8_t* kp = reinterpret_cast<int8_t*>(o.data() + size_t(65) * FA);
        for (size_t k = 0; k < size_t(15) * FA; ++k) kp[k] = -22;  // raw 0
        const int fa = 1600 + 7 * 20 + 5;  // stride 16, cell (5, 7): centre (88, 120)
        const int dd[4] = {2, 3, 4, 1};
        for (int k = 0; k < 4; ++k) fb[size_t(k * 16 + dd[k]) * FA + fa] = 127;
        o[size_t(64) * FA + fa] = uint8_t(std::lround(0.8f * 293.538635f));
        // left eye x: (2*raw + 5)*16 = 100 -> raw 0.625 -> q = 0.625*63.24 - 22
        kp[size_t(0) * FA + fa] = int8_t(std::lround(0.625f * 63.2374954f - 22));
        kp[size_t(1) * FA + fa] = int8_t(std::lround(0.25f * 63.2374954f - 22));  // y: (0.5 + 7)*16 = 120
        std::vector<Face> faces;
        face_decode(fg, o.data(), 0, FW, FW, 0.5f, 0.4f, make_letterbox(FW, FW, FW, FW), 10.f, 20.f, faces);
        CHECK(faces.size() == 1, "face: %zu faces", faces.size());
        if (faces.size() == 1) {
            const Face& fc = faces[0];  // + crop offset (10, 20)
            CHECK(std::fabs(fc.x1 - (88 - 32 + 10)) < 0.5f && std::fabs(fc.y1 - (120 - 48 + 20)) < 0.5f &&
                      std::fabs(fc.x2 - (88 + 64 + 10)) < 0.5f && std::fabs(fc.y2 - (120 + 16 + 20)) < 0.5f,
                  "face box %.1f %.1f %.1f %.1f", fc.x1, fc.y1, fc.x2, fc.y2);
            CHECK(std::fabs(fc.kps[0] - (100 + 10)) < 0.6f && std::fabs(fc.kps[1] - (120 + 20)) < 0.6f,
                  "left eye %.2f %.2f", fc.kps[0], fc.kps[1]);
            CHECK(std::fabs(fc.score - 0.8f) < 0.01f, "face score %.3f", fc.score);
        }
    }
    // yolo26_pose (320 input, A = 2100, batch 2, frame 1): box s8 l t r b in strides + score u8 + raw kps x,y s8,
    // scales/zps of the delivered p26_320_b1_int8 graph
    {
        const int FW = 320, FA = 40 * 40 + 20 * 20 + 10 * 10, B = 2;
        const float bs = 28.2397137f, ss = 261.849579f, ks = 44.3220482f;
        const int bz = 127, kz = 5;
        NpuGraph fg;
        fg.batch = B;
        fg.outs = {{0, size_t(B) * 4 * FA, bs, bz, NT_S8}, {size_t(B) * 4 * FA, size_t(B) * FA, ss, 0, NT_U8},
                   {size_t(B) * 5 * FA, size_t(B) * 10 * FA, ks, kz, NT_S8}};
        fg.out_size = size_t(B) * 15 * FA;
        int bi, si, ki;
        CHECK(face_p26_outs(fg, FA, bi, si, ki) && bi == 0 && si == 1 && ki == 2, "p26 outs %d %d %d", bi, si, ki);
        CHECK(!face_dfl_outs(fg, FA, bi, si, ki), "p26 graph taken for yolov8_face_dfl");
        std::vector<uint8_t> o(fg.out_size, 0);
        int8_t* fb = reinterpret_cast<int8_t*>(o.data()) + size_t(4) * FA;  // frame 1
        uint8_t* fs = o.data() + size_t(B) * 4 * FA + FA;
        int8_t* kp = reinterpret_cast<int8_t*>(o.data() + size_t(B) * 5 * FA) + size_t(10) * FA;
        for (size_t k = 0; k < size_t(B) * 10 * FA; ++k) reinterpret_cast<int8_t*>(o.data() + size_t(B) * 5 * FA)[k] = -kz;  // raw 0
        auto qb = [&](float v) { return int8_t(std::lround(v * bs - bz)); };
        auto qk = [&](float v) { return int8_t(std::lround(v * ks - kz)); };
        const int fa = 1600 + 7 * 20 + 5;  // stride 16, cell (5, 7): centre (88, 120)
        const float dd[4] = {2, 3, 4, 1};
        for (int k = 0; k < 4; ++k) fb[size_t(k) * FA + fa] = qb(dd[k]);
        fs[fa] = uint8_t(std::lround(0.8f * ss));
        fs[fa + 1] = uint8_t(std::lround(0.45f * ss));  // below conf 0.5
        kp[size_t(0) * FA + fa] = qk(0.75f);   // left eye x: (0.75 + 5 + 0.5) * 16 = 100
        kp[size_t(1) * FA + fa] = qk(0.f);     // y: (0 + 7 + 0.5) * 16 = 120
        kp[size_t(8) * FA + fa] = qk(-1.25f);  // right mouth x: (-1.25 + 5.5) * 16 = 68
        kp[size_t(9) * FA + fa] = qk(1.5f);    // y: (1.5 + 7.5) * 16 = 144
        std::vector<Face> faces;
        face_decode(fg, o.data(), 1, FW, FW, 0.5f, 0.4f, make_letterbox(FW, FW, FW, FW), 10.f, 20.f, faces);
        CHECK(faces.size() == 1, "p26 face: %zu faces", faces.size());
        if (faces.size() == 1) {
            const Face& fc = faces[0];  // + crop offset (10, 20)
            CHECK(std::fabs(fc.x1 - (88 - 32 + 10)) < 0.5f && std::fabs(fc.y1 - (120 - 48 + 20)) < 0.5f &&
                      std::fabs(fc.x2 - (88 + 64 + 10)) < 0.5f && std::fabs(fc.y2 - (120 + 16 + 20)) < 0.5f,
                  "p26 face box %.1f %.1f %.1f %.1f", fc.x1, fc.y1, fc.x2, fc.y2);
            CHECK(std::fabs(fc.kps[0] - (100 + 10)) < 0.4f && std::fabs(fc.kps[1] - (120 + 20)) < 0.4f &&
                      std::fabs(fc.kps[8] - (68 + 10)) < 0.4f && std::fabs(fc.kps[9] - (144 + 20)) < 0.4f &&
                      std::fabs(fc.kps[4] - (88 + 10)) < 0.4f && std::fabs(fc.kps[5] - (120 + 20)) < 0.4f,
                  "p26 kps %.2f %.2f / %.2f %.2f / %.2f %.2f", fc.kps[0], fc.kps[1], fc.kps[8], fc.kps[9], fc.kps[4], fc.kps[5]);
            CHECK(std::fabs(fc.score - 0.8f) < 0.01f, "p26 face score %.3f", fc.score);
        }
        face_decode(fg, o.data(), 0, FW, FW, 0.5f, 0.4f, make_letterbox(FW, FW, FW, FW), 0.f, 0.f, faces);
        CHECK(faces.empty(), "p26 frame 0 has %zu faces", faces.size());
        // a 160x320 crop letterboxed into 320 (s 1, px 80): x back to crop pixels
        face_decode(fg, o.data(), 1, FW, FW, 0.5f, 0.4f, make_letterbox(160, 320, FW, FW), 0.f, 0.f, faces);
        CHECK(faces.size() == 1 && std::fabs(faces[0].kps[0] - (100 - 80)) < 0.4f, "p26 letterbox kps %.2f",
              faces.empty() ? -1.f : faces[0].kps[0]);
    }
    // ---- plates (plate.hpp)
    {
        auto ch = [](float x, float y, float w, float h, char c, float s = 0.9f) {
            const char* p = std::strchr(kPlateChars, c);
            return Det{x, y, x + w, y + h, s, int(p - kPlateChars)};
        };
        // one line "51A80595", given out of order
        std::vector<Det> one;
        const char* t1 = "51A80595";
        for (int k = 7; k >= 0; --k) one.push_back(ch(10.f + 12 * k, 5, 10, 20, t1[k]));
        PlateText r1 = plate_assemble(one);
        CHECK(r1.text == "51A80595" && !r1.two_line && r1.good, "one line: %s two=%d good=%d", r1.text.c_str(), r1.two_line, r1.good);
        // two lines, tilted by 0.15 px/px: top "29H5", bottom "55131"
        std::vector<Det> two;
        const char* top = "29H5"; const char* bot = "55131";
        for (int k = 0; k < 4; ++k) two.push_back(ch(10.f + 14 * k, 5 + 0.15f * (10 + 14 * k), 11, 18, top[k]));
        for (int k = 0; k < 5; ++k) two.push_back(ch(5.f + 13 * k, 30 + 0.15f * (5 + 13 * k), 11, 18, bot[k]));
        PlateText r2 = plate_assemble(two);
        CHECK(r2.text == "29H555131" && r2.two_line && r2.good, "two lines: %s two=%d", r2.text.c_str(), r2.two_line);
        // a strongly tilted single line must stay one line (de-skew)
        std::vector<Det> tilt;
        for (int k = 0; k < 8; ++k) tilt.push_back(ch(10.f + 12 * k, 5 + 0.5f * (10 + 12 * k), 10, 20, t1[k]));
        PlateText r3 = plate_assemble(tilt);
        CHECK(r3.text == "51A80595" && !r3.two_line, "tilted: %s two=%d", r3.text.c_str(), r3.two_line);
        CHECK(plate_is_good("98A255442") && plate_is_good("30E1234") && !plate_is_good("51A8059X") && !plate_is_good("ABC"),
              "plate_is_good");
        // decode on a strides-8/16 graph: 256 input, A = 32*32 + 16*16, one char 'A' at stride-16 cell (3, 2)
        const int PW = 256, PA = 32 * 32 + 16 * 16, PN = 36;
        NpuGraph pg;
        pg.batch = 1;
        pg.outs = {{0, size_t(64) * PA, 10.f, 0, NT_S8}, {size_t(64) * PA, size_t(PN) * PA, 255.f, 0, NT_U8}};
        pg.out_size = size_t(64 + PN) * PA;
        std::vector<uint8_t> po(pg.out_size, 0);
        int8_t* pb = reinterpret_cast<int8_t*>(po.data());
        for (size_t k = 0; k < size_t(64) * PA; ++k) pb[k] = -128;
        const int pa = 1024 + 2 * 16 + 3, pd[4] = {1, 2, 1, 2};
        for (int k = 0; k < 4; ++k) pb[size_t(k * 16 + pd[k]) * PA + pa] = 127;
        po[size_t(64) * PA + size_t(10) * PA + pa] = 230;  // class 10 = 'A', 0.90
        std::vector<Det> pdets;
        plate_graph_decode(pg, po.data(), 0, PW, PW, PN, 0.4f, 0.45f, pdets);
        CHECK(pdets.size() == 1 && pdets[0].cls == 10 && std::fabs(pdets[0].x1 - (56 - 16)) < 0.5f &&
                  std::fabs(pdets[0].y1 - (40 - 32)) < 0.5f && std::fabs(pdets[0].x2 - (56 + 16)) < 0.5f,
              "plate decode: %zu dets", pdets.size());
        // ---- server_aioc parity (2026-11-24)
        // plate validity: 10 layouts + the 2-char prefix rule (DIGIT_CAR codes invalid, letter prefixes army only)
        CHECK(!plate_is_good("05A12345") && plate_is_good("51A12345") && plate_is_good("KT1234") &&
                  !plate_is_good("ZZ1234") && plate_is_good("29LD12345") && plate_is_good("12345NG"),
              "plate_is_good prefix rules");
        // assembly: an overlapping duplicate (IoU > 0.4, lower conf) is dropped; chars carry their conf
        {
            std::vector<Det> d = one;
            d.push_back(ch(11.f, 5, 10, 20, '7', 0.5f));  // near-duplicate of the first char '5' (x 10)
            PlateText r = plate_assemble(d);
            CHECK(r.text == "51A80595" && r.chars.size() == 8 && std::fabs(r.chars[0].conf - 0.9f) < 1e-4f,
                  "assemble dedup: %s (%zu chars)", r.text.c_str(), r.chars.size());
        }
        // plate color (server_aioc tests/business_cpp/test_attribute.cpp: bg / text stripes, 200 x 60)
        {
            auto plate = [](int r, int g, int b, int fr, int fg, int fb) {
                const int W = 200, H = 60;
                std::vector<uint8_t> img(size_t(W) * H * 3);
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x) {
                        const bool text = y > H / 4 && y < 3 * H / 4 && (x / (W / 10)) % 3 == 1;
                        uint8_t* p = &img[(size_t(y) * W + x) * 3];
                        p[0] = uint8_t(text ? fr : r); p[1] = uint8_t(text ? fg : g); p[2] = uint8_t(text ? fb : b);
                    }
                return std::string(plate_color(img.data(), W, H, W * 3));
            };
            struct C { int r, g, b, fr, fg, fb; const char* want; } cases[] = {
                {225, 225, 220, 0, 0, 0, "WHITE"},       {230, 190, 40, 0, 0, 0, "YELLOW"},
                {30, 70, 170, 255, 255, 255, "BLUE"},    {190, 30, 35, 255, 255, 255, "RED"},
                {180, 205, 230, 0, 0, 0, "WHITE"},       {140, 160, 150, 0, 0, 0, "WHITE"},
                {220, 160, 50, 0, 0, 0, "YELLOW"},       {200, 200, 200, 190, 190, 190, "WHITE"},
                {60, 60, 60, 10, 10, 10, ""},            {90, 90, 90, 255, 255, 255, ""},
                {150, 150, 150, 230, 230, 230, "WHITE"}, {170, 130, 40, 240, 200, 80, "YELLOW"}};
            for (const C& c : cases) {
                const std::string got = plate(c.r, c.g, c.b, c.fr, c.fg, c.fb);
                CHECK(got == c.want, "plate_color (%d,%d,%d)/(%d,%d,%d): %s, want %s", c.r, c.g, c.b, c.fr, c.fg, c.fb,
                      got.c_str(), c.want);
            }
            CHECK(std::string(plate_color(nullptr, 10, 10, 30)).empty(), "plate_color null");
        }
        // 3-level DFL graph (digit_yl11s 320): A = 40*40 + 20*20 + 10*10, one char 'B' at stride-32 cell (4, 6)
        {
            const int W3 = 320, A3 = 1600 + 400 + 100, N3 = 36;
            NpuGraph g3;
            g3.batch = 1;
            g3.outs = {{0, size_t(64) * A3, 10.f, 0, NT_S8}, {size_t(64) * A3, size_t(N3) * A3, 255.f, 0, NT_U8}};
            g3.out_size = size_t(64 + N3) * A3;
            std::vector<uint8_t> o3(g3.out_size, 0);
            int8_t* b3 = reinterpret_cast<int8_t*>(o3.data());
            for (size_t k = 0; k < size_t(64) * A3; ++k) b3[k] = -128;
            const int a3 = 2000 + 6 * 10 + 4, d3[4] = {1, 1, 1, 1};
            for (int k = 0; k < 4; ++k) b3[size_t(k * 16 + d3[k]) * A3 + a3] = 127;
            o3[size_t(64) * A3 + size_t(11) * A3 + a3] = 230;  // 'B'
            std::vector<Det> dd;
            crop_det_decode(g3, o3.data(), 0, W3, W3, N3, 0.5f, 0.5f, dd);
            // centre (4.5, 6.5) * 32 = (144, 208), distances 1 stride = 32
            CHECK(dd.size() == 1 && dd[0].cls == 11 && std::fabs(dd[0].x1 - 112) < 0.5f && std::fabs(dd[0].y2 - 240) < 0.5f,
                  "3-level decode: %zu dets", dd.size());
        }
        // YOLO26 det (reg 4, raw l t r b in strides): helmet 320, 3 classes, one head at stride-16 cell (5, 3)
        {
            const int W3 = 320, A3 = 1600 + 400 + 100, N3 = 3;
            NpuGraph g3;
            g3.batch = 1;
            g3.outs = {{0, size_t(4) * A3, 20.f, 0, NT_S8}, {size_t(4) * A3, size_t(N3) * A3, 255.f, 0, NT_U8}};
            g3.out_size = size_t(4 + N3) * A3;
            std::vector<uint8_t> o3(g3.out_size, 0);
            int8_t* b3 = reinterpret_cast<int8_t*>(o3.data());
            const int a3 = 1600 + 3 * 20 + 5;
            const float dist[4] = {1.0f, 1.5f, 2.0f, 0.5f};  // strides
            for (int k = 0; k < 4; ++k) b3[size_t(k) * A3 + a3] = int8_t(dist[k] * 20.f);
            o3[size_t(4) * A3 + size_t(1) * A3 + a3] = 240;  // no_helmet
            std::vector<Det> dd;
            crop_det_decode(g3, o3.data(), 0, W3, W3, N3, 0.5f, 0.7f, dd);
            // centre (5.5, 3.5) * 16 = (88, 56)
            CHECK(dd.size() == 1 && dd[0].cls == 1 && std::fabs(dd[0].x1 - (88 - 16)) < 0.5f &&
                      std::fabs(dd[0].y1 - (56 - 24)) < 0.5f && std::fabs(dd[0].x2 - (88 + 32)) < 0.5f &&
                      std::fabs(dd[0].y2 - (56 + 8)) < 0.5f,
                  "yolo26 decode: %zu dets", dd.size());
        }
    }
    {   // yolox_int8: 320x320, N = 2; reg int8 (scale 20 -> 0.05 steps), obj int8, cls uint8
        const int XW = 320, XA = 40 * 40 + 20 * 20 + 10 * 10, XN = 2;
        NpuGraph xg;
        xg.batch = 1;
        xg.outs = {{0, size_t(4) * XA, 20.f, 0, NT_S8}, {size_t(4) * XA, size_t(XA), 10.f, 0, NT_S8},
                   {size_t(5) * XA, size_t(XN) * XA, 10.f, -128, NT_U8}};  // cls real = (q - 128) / 10
        xg.out_size = size_t(5 + XN) * XA;
        CHECK(yolo_anchors(xg, XN) == XA && yolo_expected_anchors(XW, XW, false) == XA, "yolox anchors");
        int ri, oi, ci;
        CHECK(yolox_outs(xg, XN, XA, ri, oi, ci) && ri == 0 && oi == 1 && ci == 2, "yolox_outs");
        std::vector<uint8_t> xo(xg.out_size, 0);
        int8_t* xr = reinterpret_cast<int8_t*>(xo.data());
        int8_t* xb = xr + size_t(4) * XA;
        uint8_t* xc = xo.data() + size_t(5) * XA;
        for (int a = 0; a < XA; ++a) { xb[a] = -100; xc[a] = 0; xc[XA + a] = 0; }  // obj logit -10, cls -12.8
        // object on the stride-16 grid at (gx 7, gy 4): dx 0.5, dy 0.25, w = exp(1) strides, h = exp(0.5)
        const int xa = 1600 + 4 * 20 + 7;
        xr[xa] = 10; xr[XA + xa] = 5; xr[2 * XA + xa] = 20; xr[3 * XA + xa] = 10;
        xb[xa] = 30;                    // obj logit 3.0 -> 0.9526
        xc[XA + xa] = 128 + 25;         // class 1 logit 2.5 -> 0.9241
        // low score anchor: obj high, class low -> below conf
        xb[50] = 30; xc[50] = 128 - 20;
        std::vector<Det> xd;
        const NpuOut& rq = xg.outs[0]; const NpuOut& oq = xg.outs[1]; const NpuOut& cq = xg.outs[2];
        yolox_decode(xr, rq, xb, oq, xc, cq, XA, XN, XW, XW, 0.3f, 0.45f, {}, make_letterbox(XW, XW, XW, XW), XW, XW, xd);
        const float cx = (7 + 0.5f) * 16, cy = (4 + 0.25f) * 16, w = std::exp(1.f) * 16, h = std::exp(0.5f) * 16;
        const float sc = 1.f / (1 + std::exp(-3.f)) / (1 + std::exp(-2.5f));
        CHECK(xd.size() == 1 && xd[0].cls == 1 && std::fabs(xd[0].score - sc) < 1e-4f &&
                  std::fabs(xd[0].x1 - (cx - w / 2)) < 0.01f && std::fabs(xd[0].y2 - (cy + h / 2)) < 0.01f,
              "yolox decode: %zu dets", xd.size());
        // class filter: only class 0 allowed -> nothing
        yolox_decode(xr, rq, xb, oq, xc, cq, XA, XN, XW, XW, 0.3f, 0.45f, {1, 0}, make_letterbox(XW, XW, XW, XW), XW, XW, xd);
        CHECK(xd.empty(), "yolox class filter: %zu", xd.size());
    }
    if (fails) std::printf("dfl_test: %d FAILED\n", fails);
    else std::printf("dfl_test: all checks passed\n");
    return fails ? 1 : 0;
}
