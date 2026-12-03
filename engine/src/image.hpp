// RGB24 image helpers: resize, region copy, similarity alignment, image file loading (JPEG with EXIF orientation via
// libjpeg; anything else, or every format without libjpeg, through an ffmpeg child that writes PPM).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace aibox {

// Bilinear resize (exact 2x: box filter) of a packed sw x sh RGB image into dst (row stride dst_stride bytes).
void resize_rgb(const uint8_t* src, int sw, int sh, uint8_t* dst, int dst_stride, int dw, int dh);

// Same, but downscales by >= 2x first halve with a 2x2 box filter (no aliasing on big shrinks).
void resize_rgb_aa(const uint8_t* src, int sw, int sh, uint8_t* dst, int dst_stride, int dw, int dh);

// Copy the clamped region [x0, x0+w) x [y0, y0+h) of a packed sw x sh RGB image (w, h already clamped).
void copy_region_rgb(const uint8_t* src, int sw, int x0, int y0, int w, int h, std::vector<uint8_t>& out);

// ---- NV12 frames (in-process VPU decode, vdec.cpp): tight planes, Y w x h then interleaved UV w x h/2 (w, h even).
// Colour: BT.601 limited range with nearest chroma = exactly what the mvx VPU writes when asked for RGB24 (measured on
// a camera frame: max 1 level off), so models see the same pixels as with RGB decode.
inline size_t nv12_bytes(int w, int h) { return size_t(w) * size_t(h) * 3 / 2; }
// RGB of the region [x0, x0+rw) x [y0, y0+rh) (clamped by the caller) into dst (row stride dst_stride bytes)
void nv12_to_rgb(const uint8_t* nv12, int w, int h, int x0, int y0, int rw, int rh, uint8_t* dst, int dst_stride);
// copy_region_rgb for an NV12 source: packed RGB rw x rh in out
void copy_region_nv12(const uint8_t* nv12, int w, int h, int x0, int y0, int rw, int rh, std::vector<uint8_t>& out);
// resize_rgb (same sampling, same result as converting first) for an NV12 source
void resize_nv12_rgb(const uint8_t* nv12, int sw, int sh, uint8_t* dst, int dst_stride, int dw, int dh);
// whole frame to BGR0 (the OSD encoder's input)
void nv12_to_bgr0(const uint8_t* nv12, int w, int h, uint8_t* dst, int dst_stride);

// Least-squares 2D similarity (rotation + uniform scale + translation, no reflection) mapping the n points src
// onto dst (Umeyama). M = [a, -b, tx; b, a, ty] (row major 2x3): dst = M * [x, y, 1].
void similarity_fit(const float* src, const float* dst, int n, float M[6]);

// dst(u, v) = src(M^-1 * (u, v)) for a similarity M from similarity_fit (cv2.warpAffine convention, bilinear,
// black outside). src coordinates are shifted by (-ox, -oy) first (src is a region starting at (ox, oy)).
void warp_similarity_rgb(const uint8_t* src, int sw, int sh, float ox, float oy, const float M[6], uint8_t* dst,
                         int dw, int dh);

// Image file -> packed RGB, downscaled (aspect kept) so that max(w, h) <= max_side. false + err on failure.
bool load_image_rgb(const std::string& path, int max_side, std::vector<uint8_t>& rgb, int& w, int& h,
                    std::string& err);

}  // namespace aibox
