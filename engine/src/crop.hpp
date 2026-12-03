// Crop-stage NPU pipeline (face_det -> embedding), implemented by the Scheduler in crop.cpp:
//
//   post worker: shown, live track of a crop_of class, at most every crop_interval_s -> head + upper-body region of
//     the decoded frame (copied) -> CropItem -> queue of the face_det model (all cameras; --crop-queue, drop oldest)
//   {"cmd":"embed"}: image file -> CropItem with req (never dropped) -> same queue
//   crop thread: per model, once B_max items are queued or the oldest waited --crop-batch-wait-ms, packs the batch
//     (graph picked by measured items/ms) -> NPU thread, which runs it only when no detector batch is ready
//   crop thread on completion: face_det -> best face (embed request: largest) -> quality, 5-point alignment ->
//     queue of each embedding model chained after it ("after"), or attr kind face_det when there is none;
//     embedding -> dequantised, L2-normalised vector -> attr kind face_emb (or the embed reply).
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "attr_gate.hpp"
#include "camera.hpp"
#include "json.hpp"
#include "models/face.hpp"
#include "plate_gate.hpp"

namespace aibox {

struct CropItem {
    std::string cam, cls;  // empty cam = embed request
    int track = -1;
    long long ts = 0;      // frame wall clock (ms)
    double t_queued = 0;   // mono ms when queued for the current model
    std::shared_ptr<const CamConfig> cfg;  // camera models (for the "after" chain)
    // face_det input: an RGB region (iw x ih) of the frame (fw x fh) starting at (ox, oy)
    std::vector<uint8_t> img;
    int iw = 0, ih = 0, fw = 0, fh = 0;
    float ox = 0, oy = 0;
    float pcx = 0, pw = 0;  // person box centre x and width: prefers the track's own face
    Letterbox lb;           // face_det input letterbox (set when packed)
    // after face_det
    std::string det_id;
    Face face;
    std::vector<uint8_t> aligned;  // embedding input (in_w x in_h RGB)
    // {"cmd":"embed"}
    std::string req, emb_id;
    // plates: img = vehicle crop (plate_det / plate_kpt) or the plate cut out of it / warped straight (plate_ocr);
    // plate box in frame pixels
    float plate_conf = 0;
    float plate_box[4] = {0, 0, 0, 0};
    // plate_kpt: the 4 corners the plate was warped from (TL TR BR BL, x y in frame pixels) when has_quad
    bool has_quad = false;
    float quad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    // plate crops only (prio >= 0): queue priority (plate_gate.hpp, refreshed at every push), the track's read
    // state, this crop's try index, the vehicle box it was cut for (frame pixels) and, after plate_det, the plate
    // with a margin for the attr's event image (pjw x pjh RGB)
    int prio = -1;
    std::shared_ptr<PlateTrack> ptrack;
    int try_n = 0;
    float vbox[4] = {0, 0, 0, 0};
    std::vector<uint8_t> pjpg;
    int pjw = 0, pjh = 0;
    // vehicle_attr crops (attr_gate.hpp): img = the car box (+5 %) already resized to the model input; the model's
    // thread stores the result conf here (the gate decides on a retry from it); try_n = 1 for the retry
    std::shared_ptr<AttrResult> ares;
    // helmet samples (helmet_gate.hpp): img = the motorbike box (bike filter, classify) or its top half (helmet
    // detector, crop_det; ox / oy = its frame origin); img2 = the top half kept for the detector after the filter
    // (iw2 x ih2 at ox2, oy2); vbox = the bike box; try_n = the sample number; others = the frame's other motorbike
    // tracks [{"track", "box": [x1, y1, x2, y2] normalised}]; bike = the filter's label ("" = no filter)
    std::vector<uint8_t> img2;
    int iw2 = 0, ih2 = 0;
    float ox2 = 0, oy2 = 0;
    json others;
    std::string bike;
    float bike_conf = 0;
};

struct CropBatch {
    std::shared_ptr<ModelRt> m;
    NpuGraph* g = nullptr;
    std::vector<std::shared_ptr<CropItem>> items;
    std::vector<uint8_t> in, out;
    double npu_ms = 0;
};

}  // namespace aibox
