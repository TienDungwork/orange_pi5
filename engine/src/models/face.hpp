// Face models of the crop stage (ARCHITECTURE.md §2, §5):
//   face_det  output formats yolov8_face_dfl / yolo26_pose: see face_dfl_outs / face_p26_outs below.
//   face_det  output format yolov8_face_p1: tensor [B, 20, A] (A = anchors of strides 8/16/32), per anchor
//             x1, y1, x2, y2 (0..1 of the input), score (0..1), then 5 x (kx, ky (0..1), visibility);
//             input NHWC RGB, real value = pixel / 255, letterboxed centred with black padding.
//   embedding ArcFace-style: input NCHW (or NHWC) RGB, real value = (pixel - mean) / std, output [B, dim]
//             -> L2-normalised vector.
// Inputs of any integer type (and f32) are quantised by a 256-entry LUT built from the graph descriptor.
#pragma once

#include <vector>

#include "../common.hpp"
#include "model.hpp"

namespace aibox {

struct Face {
    float x1 = 0, y1 = 0, x2 = 0, y2 = 0, score = 0;
    float kps[10] = {};  // left eye, right eye, nose, left mouth, right mouth (x, y), same pixels as the box
    float q = 0;         // quality 0..1 (face_quality)
};

bool face_det_load(ModelRt& m);   // m.net (FaceDet), false + m.error on failure
bool embedding_load(ModelRt& m);  // m.net (Embedding), m.net->num_classes = vector dim

int face_anchors(int in_w, int in_h);

// yolov8_face_dfl graphs (cut before the box decode, all INT8): indexes of the box [B,64,A] / score [B,1,A] /
// kps [B,15,A] tensors in g.outs (by size). false if g is not such a graph.
bool face_dfl_outs(const NpuGraph& g, int A, int& box, int& score, int& kps);
// yolo26_pose graphs (YOLO26n-pose one2one head cut before the decode, all INT8): box [B,4,A] l t r b in strides /
// score [B,1,A] sigmoid / kps [B,10,A] raw x,y (decoded (raw + g + 0.5) * s). false if g is not such a graph.
bool face_p26_outs(const NpuGraph& g, int A, int& box, int& score, int& kps);

// Pixel byte -> quantised graph input for real = pixel * a + b.
struct InputLut {
    int type = NT_U8;
    int32_t qi[256];
    float qf[256];
};
void make_lut(const NpuGraph& g, float a, float b, InputLut& lut);

// Frame `index` of a face_det batch input: letterbox the RGB image (w x h) centred into in_w x in_h with black.
Letterbox pack_face_input(const InputLut& lut, const uint8_t* rgb, int w, int h, int in_w, int in_h, void* dst,
                          int index);
// Frame `index` of an embedding batch input from an aligned in_w x in_h RGB face.
void pack_embedding_input(const InputLut& lut, const uint8_t* rgb, int in_w, int in_h, bool nchw, void* dst,
                          int index);
// Zero (real 0 / black) frames [from, to) of a batch input (padding of a partial batch).
void pack_blank(const InputLut& lut, size_t frame_elems, int from, int to, void* dst);

// Faces of frame `index` (score >= conf, NMS), mapped back through the letterbox, then offset by (ox, oy).
void face_decode(const NpuGraph& g, const void* out, int index, int in_w, int in_h, float conf, float nms_iou,
                 const Letterbox& lb, float ox, float oy, std::vector<Face>& faces);

// 0..1 from detector score, face width and a frontality check of the 5 keypoints (yaw: nose/mouth vs eye
// midpoint; pitch: nose height between eyes and mouth), roll-invariant.
float face_quality(const Face& f);

// 5-point similarity alignment to the ArcFace template (112x112, scaled to `size`), warped from an RGB image
// region (w x h) that starts at (ox, oy) in the keypoints' pixel frame.
void face_align(const uint8_t* rgb, int w, int h, float ox, float oy, const float kps[10], int size, uint8_t* out);

// Dequantised, L2-normalised vector of frame `index`.
void embedding_vec(const NpuGraph& g, const void* out, int index, int dim, std::vector<float>& v);

}  // namespace aibox
