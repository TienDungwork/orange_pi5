// Placeholder models: ocr_ctc, classify (and any crop-stage yolo_det, e.g. plate_det). face_det and embedding are
// real (face.hpp, crop pipeline in crop.cpp).
// Loading only checks that every file exists and is readable; the run hooks are called by the scheduler with the
// real cadence (crop: at most once per track per --crop-interval; lowfps: at the model fps) but never emit "attr".
// Replace these with real decoders when the models arrive.
#pragma once

#include <vector>

#include "../common.hpp"
#include "model.hpp"

namespace aibox {

bool stub_load(ModelRt& m);

// Crop stage: frame = decoded RGB (sw x sh), box = track box in decoded pixels. Returns attrs to emit (none yet).
std::vector<json> stub_run_crop(ModelRt& m, const std::string& cam, int track, const uint8_t* frame, int sw, int sh,
                                const Det& box);
// Lowfps stage on the whole frame (non-detector types). Returns attrs to emit (none yet).
std::vector<json> stub_run_frame(ModelRt& m, const std::string& cam, const uint8_t* frame, int sw, int sh);

}  // namespace aibox
