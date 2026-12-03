// License plates (ported from the Orange Pi 5 ALPR, D:\Work\ATIN\pi-cix\alpr-import\ALPR_SPEC.md):
//   vehicle track (coco6 car/motorbike/bus/truck) -> vehicle crop -> plate_det (yolo11n P3/P4, 512, 1 class)
//   -> best plate, cut exactly -> plate_ocr (yolo11n P3/P4, 256, 36 classes 0-9 A-Z: one box per character)
//   -> assemble (de-skewed 1 / 2 rows, left to right) -> attr kind "plate" (text, conf, good, two_line, box)
//   or, in place of plate_det, plate_kpt (yolo11n-pose, 320): the plate's 4 corners -> perspective-warped straight
//   -> the same plate_ocr (attr adds "quad")
//   vehicle_attr (EfficientNet-B1, 240 stretched; NPU graph, or ONNX on the CPU with runtime cpu): brand / color /
//   seat logits -> attr kind "vehicle_attr", once per car track (attr_gate.hpp).
// Detector graphs use the yolo11_dfl layout of coco6 (box [B,64,A] int8 DFL logits + cls [B,nc,A] after sigmoid)
// with only the stride 8 and 16 grids (A = (h/8)(w/8) + (h/16)(w/16)). Inputs are letterboxed with pad 114.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "../common.hpp"
#include "model.hpp"

namespace aibox {

int plate_anchors(int in_w, int in_h, int levels = 2);  // strides 8 + 16 (levels 3: + 32)

// type plate_det (1 class) / plate_ocr (36 classes) / crop_det (classes): yolo11_dfl (box 64 DFL logits) or yolo26_det
// (box 4 raw l t r b in strides), strides 8/16 or 8/16/32 (told apart by the output sizes)
bool plate_det_load(ModelRt& m);
// type classify: one [B, classes] logits output (e.g. server_aioc's bad_good_bike_b0, 240 stretched)
bool classify_load(ModelRt& m);
// best class index of item `index` (-1 = bad graph) and its softmax probability
int classify_decode(const NpuGraph& g, const void* out, int index, int nc, float& prob);
bool vehicle_attr_load(ModelRt& m);  // type vehicle_attr: 3 outputs (brand 30, color 7, seat 6 logits)

// type plate_kpt: the pi5 ALPR's keypoint plate locator (yolo11n-pose, 320, kpt_plate_320_i8.rknn), a cheaper
// alternative to plate_det (RK3588: ~5 vs ~10 core-ms per crop). 9 outputs, NCHW, 3 branches (strides 8/16/32) of
// [box 64 ch (DFL, unused), conf 1 ch (sigmoid), kpt nk ch (4 corners TL TR BR BL x (x, y, vis), raw)].
// The plate = the grid cell with the highest conf (optionally only cells whose centre lies in an ROI); its corners
// are decoded as ultralytics Pose.kpts_decode: x = (raw_x * 2 + gx) * stride, y likewise, vis = sigmoid(raw_v).
bool plate_kpt_load(ModelRt& m);
struct KptPlate {
    float conf = 0;
    float k[12] = {};  // TL TR BR BL: x, y (network-input pixels), visibility
};
// roi = {x0, y0, x1, y1} in network-input pixels or nullptr. false = no cell (empty ROI / bad outputs).
bool plate_kpt_decode(const NpuGraph& g, const void* out, int index, int in_w, int in_h, const float* roi,
                      KptPlate& p);

// The pi5 ALPR's PlateReader::locate_kpt on one vehicle crop (iw x ih, letterboxed by lb into the graph input):
// the best cell whose centre lies in the ROI (crop x 0.15-0.85, y 0.35-1.0, >= 2 % off the border; roi false:
// anywhere) with conf >= conf_thr; with the ROI the decoded plate centre must lie in it too and the corners must not
// touch the crop border. box = the corners' bounding box (int truncation, clamped to the crop). When all 4 corners
// have visibility >= vis_thr (or 3 of them: the 4th completes the parallelogram, as server_aioc) and the quad is
// >= 10 x 6, warp = true: the quad (TL TR BR BL) is to be warped to w x h = (longest top/bottom side) x (longest
// left/right side), capped at 1024 x 384; else the box is cut.
struct KptLocated {
    float conf = 0;
    int x1 = 0, y1 = 0, x2 = 0, y2 = 0;  // crop pixels
    bool warp = false;
    float q[8] = {};                     // crop pixels
    int w = 0, h = 0;
    float vmin = 0;                      // lowest corner visibility
};
bool plate_kpt_locate(const NpuGraph& g, const void* out, int index, int in_w, int in_h, const Letterbox& lb, int iw,
                      int ih, float conf_thr, float vis_thr, bool roi, KptLocated& r);

// Perspective warp of the quad q (TL TR BR BL, x y pairs in src pixels) of a packed sw x sh RGB image to w x h
// (cv2.getPerspectiveTransform + warpPerspective INTER_LINEAR, BORDER_REPLICATE; the pi5 ALPR's warp_quad).
// false (dst black) when the quad is degenerate.
bool warp_quad_rgb(const uint8_t* src, int sw, int sh, const float q[8], int w, int h, std::vector<uint8_t>& dst);

// One item of a crop detector graph (plate_det_load formats) -> boxes in network-input pixels, per-class NMS,
// score-descending. plate_graph_decode = the same (older name).
void crop_det_decode(const NpuGraph& g, const void* out, int index, int in_w, int in_h, int nc, float conf,
                     float nms_iou, std::vector<Det>& dets);
void plate_graph_decode(const NpuGraph& g, const void* out, int index, int in_w, int in_h, int nc, float conf,
                        float nms_iou, std::vector<Det>& dets);

// Character boxes (plate-crop pixels, cls = index into kPlateChars) -> plate text.
extern const char kPlateChars[37];  // "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
struct PlateChar {
    char c;
    float conf;
};
struct PlateText {
    std::string text;
    std::vector<PlateChar> chars;  // text order, with each character's score
    bool two_line = false;
    bool good = false;      // a valid Vietnamese plate (plate_is_good)
    float char_conf = 0;    // mean character score
};
PlateText plate_assemble(const std::vector<Det>& chars);  // server_aioc char_assembler
bool plate_is_good(const std::string& text);              // server_aioc isPlateValid (10 layouts + prefix rule)
// server_aioc plate_color: "WHITE" | "YELLOW" | "BLUE" | "RED", "" = unknown; rgb = the plate (warped straight)
const char* plate_color(const uint8_t* rgb, int w, int h, int stride);

// vehicle_attr outputs of one item -> {brand, brand_conf, color, color_conf, seat, seat_conf}
json vehicle_attr_decode(const NpuGraph& g, const void* out, int index);
// same from raw float logits, one vector per head in any order (runtime cpu: ONNX outputs brand / color / seat)
json vehicle_attr_decode(const std::vector<std::vector<float>>& logits);
// output element counts (batch 1) are the three heads 30 / 7 / 6
bool vehicle_attr_check_outputs(const std::vector<size_t>& sizes, std::string& err);

}  // namespace aibox
