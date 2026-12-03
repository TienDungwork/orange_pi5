// Generic YOLO detector, two output formats:
// yolo11_normboxes_int8: int8 tensor [B, 4+N, A]: rows 0..3 = cx, cy, w, h normalised to the NPU input (decoded
//   in the graph, whose DFL softmax then has to run in FP16 on the NPU), rows 4..4+N-1 = class scores.
// yolo11_dfl_int8: graph cut before the DFL decode, all INT8 (~18 % faster on the Zhouyi NPU), two int8 tensors:
//   "box" [B, 64, A] raw DFL logits (channel = side*16 + bin, sides l, t, r, b) and "cls" [B, N, A] class scores
//   after sigmoid (int8 or uint8: the CIX compiler picks uint8 for it). The CPU decodes only anchors whose best allowed class reaches conf: softmax over the 16 bins of
//   each side in float, expectation = distance in strides from the anchor centre ((x+0.5, y+0.5) * stride; anchors
//   are the stride 8, 16, 32 grids in row-major order).
// yolox_int8: YOLOX head with decode off, three tensors: "reg" [B, 4, A] raw (dx, dy, log w, log h in strides),
//   "obj" [B, 1, A] and "cls" [B, N, A] logits (int8 or uint8). Anchors are the stride 8, 16, 32 grids row-major;
//   centre = (d + grid index) * stride, size = exp(log) * stride, score = sigmoid(obj) * sigmoid(cls).
// yolo11_dfl_p34: as yolo11_dfl_int8 for a P3/P4 model (strides 8 and 16 only, A = H/8*W/8 + H/16*W/16).
// Everywhere real = (q + zp) / scale (per tensor).
#pragma once

#include <string>
#include <vector>

#include "../common.hpp"
#include "model.hpp"

namespace aibox {

// Loads all batch graphs of a yolo_det model into m.net and validates the output shape. false + m.error on failure.
bool yolo_load(ModelRt& m);

// Anchors per frame of graph g (either format).
int yolo_anchors(const NpuGraph& g, int num_classes);

// Anchors of a W x H input: strides 8/16/32, or 8/16 for a P3/P4 graph (yolo11_dfl_p34).
int yolo_expected_anchors(int in_w, int in_h, bool p34);

// yolo11_dfl_int8 / _p34: indexes of the box / cls tensors in g.outs (by size); false if the graph does not have them.
bool yolo_dfl_outs(const NpuGraph& g, int num_classes, int A, int& box, int& cls);

// yolox_int8: indexes of the reg / obj / cls tensors in g.outs; false if the graph does not have them.
bool yolox_outs(const NpuGraph& g, int num_classes, int A, int& reg, int& obj, int& cls);

// yolox_int8, one frame: reg = its [4, A], obj = its [1, A], cls = its [N, A] (each int8 or uint8 per its NpuOut).
void yolox_decode(const void* reg, const NpuOut& rq, const void* obj, const NpuOut& oq, const void* cls,
                  const NpuOut& cq, int A, int N, int in_w, int in_h, float conf, float nms_iou,
                  const std::vector<char>& allowed, const Letterbox& lb, int sw, int sh, std::vector<Det>& out);

// Decodes one frame: best allowed class per anchor >= conf, class-aware NMS, letterbox undone, clamped to the
// decoded frame (sw x sh). allowed[c] != 0 enables class c (empty = all).
void yolo_decode(const int8_t* p, int A, int N, float scale, int zp, int in_w, int in_h, float conf, float nms_iou,
                 const std::vector<char>& allowed, const Letterbox& lb, int sw, int sh, std::vector<Det>& out);

// yolo11_dfl_int8, one frame: box = its [64, A] int8 logits, cls = its [N, A] scores (cq.type int8 or uint8).
void yolo_dfl_decode(const int8_t* box, const NpuOut& bq, const void* cls, const NpuOut& cq, int A, int N,
                     int in_w, int in_h, float conf, float nms_iou, const std::vector<char>& allowed,
                     const Letterbox& lb, int sw, int sh, std::vector<Det>& out);

}  // namespace aibox
