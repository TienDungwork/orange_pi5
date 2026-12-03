// Event images (port of runner/aibox_runner/annotate.py): the rule zone / line, event box, label and time drawn on
// the engine snapshot; head (face) crop, plate crop, person crop. Inputs and outputs are JPEG bytes.
#pragma once

#include <optional>
#include <string>

#include "rules/base.hpp"

namespace aibox {

// nullopt when the snapshot cannot be decoded
std::optional<std::string> annotate(const std::string& jpeg, const Event& ev, int quality = 85);
// upper part of a person box (head + shoulders), or a head box (head_box: the whole head with a margin), at most
// max_side px ("face_crop" media)
std::optional<std::string> head_crop(const std::string& jpeg, const BBox& bbox, int quality = 88, int max_side = 256,
                                     bool head_box = false);
// a whole JPEG (the engine's head crop of a face) at most max_side px, with an optional label
std::optional<std::string> shot_image(const std::string& jpeg, const std::optional<std::string>& label,
                                      int quality = 88, int max_side = 480);
// the plate with a margin, enlarged to at least min_w px wide ("plate_crop" media)
std::optional<std::string> plate_crop(const std::string& jpeg, const BBox& plate, int quality = 90, int min_w = 320);
// the event's person / object (padded box), at most max_side px, with its label (events.image = person_crop)
std::optional<std::string> object_crop(const std::string& jpeg, const BBox& bbox, const std::optional<std::string>& label,
                                       int quality = 88, int max_side = 480);

}  // namespace aibox
