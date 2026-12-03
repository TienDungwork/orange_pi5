#include "control_plane.hpp"

namespace aibox {

static json media_item(const std::string& jpeg, const std::string& label) {
    return {{"content_base64", b64encode(jpeg)},
            {"content_type", "image/jpeg"},
            {"media_type", "crop"},
            {"label", label},
            {"filename", label + ".jpg"}};
}

json aiboxd_event_body(const OutgoingEvent& ev) {
    json body = ev.payload;
    if (!py_truthy(get_or_null(body, "image_base64")) && !ev.image.empty()) body["image_base64"] = b64encode(ev.image);
    if (!py_truthy(get_or_null(body, "media")) && !ev.crop.empty())
        body["media"] = json::array({media_item(ev.crop, ev.crop_label)});
    if (ev.best_shot) {  // Nx mode: aiboxd stores it as the event crop
        if (!body.contains("media") || !body["media"].is_array()) body["media"] = json::array();
        json item = media_item(*ev.best_shot, "best_shot");
        item["ephemeral"] = true;
        body["media"].push_back(item);
    }
    return body;
}

}  // namespace aibox
