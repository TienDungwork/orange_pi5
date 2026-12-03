// Unit checks of the face helpers (alignment, quality, input quantisation, yolov8_face_p1 decode).
// Built and run by tests/build_fake.sh (x86, no NPU):  build-fake/face_test
#include <cmath>
#include <cstdio>
#include <vector>

#include "image.hpp"
#include "models/face.hpp"

using namespace aibox;

static int fails = 0;
static void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++fails;
}

namespace aibox {  // engine symbols the helpers reference
static Options g_o;
const Options& opts() { return g_o; }
std::atomic<bool> g_stop{false};
void emit(const json&) {}
void logf(const char*, const char*, ...) {}
}  // namespace aibox

static const float kTpl[10] = {38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f, 71.7366f,
                               41.5493f, 92.3655f, 70.7299f, 92.2041f};

int main() {
    // keypoints = template rotated 25 deg, scaled 1.7, at (210, 160) of a frame; the region starts at (60, 40)
    const float a = 25 * float(M_PI) / 180, s = 1.7f;
    float kps[10];
    for (int k = 0; k < 5; ++k) {
        const float x = kTpl[2 * k] - 56, y = kTpl[2 * k + 1] - 56;
        kps[2 * k] = 210 + s * (std::cos(a) * x - std::sin(a) * y);
        kps[2 * k + 1] = 160 + s * (std::sin(a) * x + std::cos(a) * y);
    }
    float M[6];
    similarity_fit(kps, kTpl, 5, M);
    double err = 0;
    for (int k = 0; k < 5; ++k) {
        const float u = M[0] * kps[2 * k] + M[1] * kps[2 * k + 1] + M[2];
        const float v = M[3] * kps[2 * k] + M[4] * kps[2 * k + 1] + M[5];
        err = std::max(err, std::hypot(double(u - kTpl[2 * k]), double(v - kTpl[2 * k + 1])));
    }
    check(err < 1e-3, "similarity_fit maps the keypoints onto the template");

    const int ox = 60, oy = 40, W = 340, H = 260;  // region of the frame
    std::vector<uint8_t> img(size_t(W) * H * 3, 0);
    for (int k = 0; k < 5; ++k)  // white 5x5 dot at each keypoint
        for (int dy = -2; dy <= 2; ++dy)
            for (int dx = -2; dx <= 2; ++dx) {
                const int x = int(std::lround(kps[2 * k])) - ox + dx, y = int(std::lround(kps[2 * k + 1])) - oy + dy;
                if (x >= 0 && y >= 0 && x < W && y < H)
                    for (int c = 0; c < 3; ++c) img[(size_t(y) * W + x) * 3 + c] = 255;
            }
    std::vector<uint8_t> al(112 * 112 * 3);
    face_align(img.data(), W, H, ox, oy, kps, 112, al.data());
    bool dots = true;
    for (int k = 0; k < 5; ++k) {
        const int x = int(std::lround(kTpl[2 * k])), y = int(std::lround(kTpl[2 * k + 1]));
        dots = dots && al[(size_t(y) * 112 + x) * 3] > 150;
    }
    check(dots, "face_align puts the keypoints at the ArcFace template");
    check(al[(56 * 112 + 56) * 3] < 20 && al[0] == 0, "face_align: background black, outside the region black");

    Face f;
    f.score = 0.9f;
    for (int k = 0; k < 10; ++k) f.kps[k] = kps[k];
    f.x1 = 150; f.x2 = 270; f.y1 = 90; f.y2 = 240;
    const float q_front = face_quality(f);
    Face t = f;  // turned head: nose and mouth shifted towards one eye
    const float de = std::hypot(kps[2] - kps[0], kps[3] - kps[1]);
    for (int k : {2, 3, 4}) { t.kps[2 * k] += 0.35f * de * std::cos(a); t.kps[2 * k + 1] += 0.35f * de * std::sin(a); }
    const float q_turned = face_quality(t);
    Face sm = f;
    sm.x2 = sm.x1 + 24;
    std::printf("  info q frontal %.3f turned %.3f small %.3f\n", q_front, q_turned, face_quality(sm));
    check(q_front > 0.9f && q_turned < 0.3f && face_quality(sm) < 0.5f, "quality: frontal > turned, small");

    NpuGraph g;  // arcface int16 input: scale 32796.7, zp 0; real = (p - 127.5) / 127.5
    g.in_type = NT_S16;
    g.in_scale = 32796.7f;
    InputLut lut;
    make_lut(g, 1 / 127.5f, -1.f, lut);
    check(lut.qi[255] == 32767 && lut.qi[0] == -32768 && lut.qi[128] == 129, "s16 input LUT (clamped, rounded)");
    g.in_type = NT_U8;
    g.in_scale = 258.79f;
    make_lut(g, 1 / 255.f, 0.f, lut);
    check(lut.qi[255] == 255 && lut.qi[100] == 101 && lut.qi[0] == 0, "u8 input LUT for scale 258.79");

    // yolov8_face_p1 decode: one face at anchor 7 of a 320x320 b1 output, int8 scale 200 zp 100, letterbox of a
    // 160 x 320 crop (s = 1, px = 80) placed at (500, 100) of the frame
    const int A = face_anchors(320, 320);
    NpuGraph o;
    o.batch = 1; o.out_type = NT_S8; o.scale = 200; o.zp = 100;
    std::vector<int8_t> out(size_t(20) * A, int8_t(-100));  // real 0
    auto qv = [](float r) { return int8_t(std::lround(r * 200) - 100); };
    const float box[4] = {100.f / 320, 50.f / 320, 180.f / 320, 150.f / 320};
    for (int r = 0; r < 4; ++r) out[size_t(r) * A + 7] = qv(box[r]);
    out[size_t(4) * A + 7] = qv(0.8f);
    for (int k = 0; k < 5; ++k) {
        out[size_t(5 + 3 * k) * A + 7] = qv((100 + 16.f * k) / 320);
        out[size_t(6 + 3 * k) * A + 7] = qv((60 + 15.f * k) / 320);
    }
    out[size_t(4) * A + 9] = qv(0.3f);  // below threshold
    Letterbox lb = make_letterbox(160, 320, 320, 320);
    std::vector<Face> faces;
    face_decode(o, out.data(), 0, 320, 320, 0.5f, 0.4f, lb, 500, 100, faces);
    check(faces.size() == 1, "decode: one face above the threshold");
    if (!faces.empty()) {
        const Face& d = faces[0];
        std::printf("  info face %.1f %.1f %.1f %.1f score %.3f kp0 %.1f,%.1f\n", d.x1, d.y1, d.x2, d.y2, d.score,
                    d.kps[0], d.kps[1]);
        check(std::fabs(d.x1 - (100 - 80 + 500)) < 1 && std::fabs(d.y1 - 150) < 1 && std::fabs(d.x2 - 600) < 1 &&
              std::fabs(d.y2 - 250) < 1 && std::fabs(d.score - 0.8f) < 0.01f,
              "decode: box mapped through letterbox + region origin");
        check(std::fabs(d.kps[0] - 520) < 1 && std::fabs(d.kps[1] - 160) < 1, "decode: keypoints mapped");
    }

    std::printf("\n%s: %d failure(s)\n", fails ? "FAILED" : "PASSED", fails);
    return fails ? 1 : 0;
}
