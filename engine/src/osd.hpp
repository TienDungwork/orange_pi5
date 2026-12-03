// Annotated video out ("OSD", as DeepStream nvdsosd + nvv4l2h264enc): the tracked boxes of each processed frame are
// drawn on that very frame (no lag between video and boxes) and the frame goes to the VPU H.264 encoder (mvx, via
// libavcodec h264_v4l2m2m), then out as RTSP (go2rtc: rtsp://127.0.0.1:8554/osd/<cam>). One thread per camera; the
// stream runs at the camera's analysis fps, or less (--osd-fps). Enabled per camera with --osd-cams (or
// AIBOX_OSD_CAMS): "2,5" | "all".
#pragma once

#include <string>
#include <vector>

#include "camera.hpp"

namespace aibox {

struct OsdBox {
    float x1, y1, x2, y2;  // decoded-frame pixels (the smoothed output box)
    std::string cls;
    int track = 0;
    bool held = false;
};

bool osd_enabled(const std::string& cam);
// post worker: one processed frame (RGB sw x sh) and its boxes; queued (the oldest dropped), drawn + encoded later
void osd_frame(const std::string& cam, const FramePtr& fr, int sw, int sh, std::vector<OsdBox> boxes);
// every engine output line: plate texts become box labels
void osd_note(const json& j);
void osd_stop();
bool osd_built();

}  // namespace aibox
