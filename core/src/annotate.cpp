#include "annotate.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "image.hpp"
#include "rules/camera_rules.hpp"  // class_label

namespace aibox {

static const Rgb RED{239, 68, 68};
static const Rgb ZONE{245, 158, 11};
static const Rgb WHITE{255, 255, 255};
static const Rgb BLACK{0, 0, 0};

// frame-normalised coordinate -> pixel: NaN / inf / huge values would make the int cast undefined (and the line
// drawing loop ~2^31 steps); clamped to a margin around the image (from the C2 memory-safety pass)
static int ipx(double v, int n) {
    if (!std::isfinite(v)) return 0;
    return static_cast<int>(std::min(3.0, std::max(-2.0, v)) * n);
}

static void text_box(const Font* f, const std::string& text, int size, int& l, int& t, int& r, int& b) {
    if (f) {
        f->text_bbox(text, size, l, t, r, b);
        return;
    }
    l = 0;  // no font: an estimate for the label background
    t = 0;
    r = static_cast<int>(static_cast<double>(text.size()) * size * 0.55);
    b = size;
}

static void label(Image& img, const Font* f, int x, int y, const std::string& text, Rgb color, int size) {
    int l, t, r, b;
    text_box(f, text, size, l, t, r, b);
    int tw = r - l, th = b - t;
    x = std::max(0, std::min(x, img.w - tw - 8));
    y = (y - th - 8 >= 0) ? y - th - 8 : y + 2;  // above the box, or inside when it touches the top edge
    fill_rect(img, x, y, x + tw + 8, y + th + 6, color);
    if (f) f->draw(img, x + 4 - l, y + 3 - t, text, size, WHITE);
}

std::optional<std::string> annotate(const std::string& jpeg, const Event& ev, int quality) {
    Image img;
    if (!jpeg_decode(jpeg, img)) return std::nullopt;
    auto font = Font::load_default();
    const Font* f = font.get();
    int w = img.w, h = img.h;
    int lw = std::max(2, w / 400);
    auto px = [&](const Point& p) { return std::make_pair(ipx(p.x, w), ipx(p.y, h)); };
    if (ev.polygon) {
        std::vector<std::pair<int, int>> pts;
        for (const auto& p : *ev.polygon) pts.push_back(px(p));
        fill_polygon_alpha(img, pts, RED, 46);
        for (size_t i = 0; i < pts.size(); ++i) {
            const auto& a = pts[i];
            const auto& b = pts[(i + 1) % pts.size()];
            draw_line(img, a.first, a.second, b.first, b.second, RED, lw);
        }
    }
    if (ev.line) {
        auto a = px(ev.line->first), b = px(ev.line->second);
        draw_line(img, a.first, a.second, b.first, b.second, RED, lw + 1);
        int r = lw * 3;
        const char* names[] = {"A", "B"};
        int i = 0;
        for (const auto& p : {a, b}) {
            fill_ellipse(img, p.first - r, p.second - r, p.first + r, p.second + r, RED, WHITE);
            if (f) f->draw(img, p.first + r + 2, p.second - r - 2, names[i], std::max(14, h / 40), WHITE);
            ++i;
        }
    }
    if (ev.bbox) {
        const BBox& bx = *ev.bbox;
        int x1 = ipx(bx.x, w), y1 = ipx(bx.y, h);
        int x2 = ipx(bx.x + bx.w, w), y2 = ipx(bx.y + bx.h, h);
        draw_rect(img, x1, y1, x2, y2, RED, lw + 1);
        // the rule's label (name, plate, "Xe máy - 42 km/h"), else the Vietnamese type ("Người"); no track id and no
        // detector score (2026-11-23: "person 1402478087 0.91" meant nothing to an operator)
        std::string text = (ev.label && !ev.label->empty()) ? *ev.label
                           : (ev.cls && !ev.cls->empty()) ? class_label(*ev.cls)
                                                          : ev.title;
        label(img, f, x1, y1, text, RED, std::max(14, h / 32));
    }
    if (ev.plate_box) {
        const BBox& pb = *ev.plate_box;
        draw_rect(img, ipx(pb.x, w), ipx(pb.y, h), ipx(pb.x + pb.w, w), ipx(pb.y + pb.h, h), ZONE, std::max(2, lw));
    }
    int size = std::max(14, h / 36);
    std::string caption = local_stamp(ev.ts) + "  " + ev.title;
    if (f) f->draw(img, 10, h - 12 - size, caption, size, WHITE, 2, BLACK);
    if (ev.image_max_w && img.w > *ev.image_max_w) {  // drawn at full size, stored smaller
        double s = static_cast<double>(*ev.image_max_w) / img.w;
        img = resize(img, *ev.image_max_w, std::max(1, static_cast<int>(img.h * s)));
        quality = std::min(quality, 80);
    }
    return jpeg_encode(img, quality);
}

std::optional<std::string> head_crop(const std::string& jpeg, const BBox& bb, int quality, int max_side, bool head_box) {
    Image img;
    if (!jpeg_decode(jpeg, img)) return std::nullopt;
    int w = img.w, h = img.h;
    if (bb.w <= 0 || bb.h <= 0) return std::nullopt;
    double x0, x1, y0, y1;
    if (head_box) {  // the box is the head: all of it, 20 % margin (the person-box rule cut a head box in half)
        x0 = std::max(0.0, bb.x - bb.w * 0.2), x1 = std::min(1.0, bb.x + bb.w * 1.2);
        y0 = std::max(0.0, bb.y - bb.h * 0.2), y1 = std::min(1.0, bb.y + bb.h * 1.2);
    } else {
        double ch = std::min(bb.h, std::max(bb.h * 0.4, bb.w * 1.1));  // head region: top 40 % of the box
        x0 = std::max(0.0, bb.x - bb.w * 0.1), x1 = std::min(1.0, bb.x + bb.w * 1.1);
        y0 = std::max(0.0, bb.y - bb.h * 0.03), y1 = std::min(1.0, bb.y + ch);
    }
    int b0 = static_cast<int>(x0 * w), b1 = static_cast<int>(y0 * h), b2 = static_cast<int>(x1 * w),
        b3 = static_cast<int>(y1 * h);
    if (b2 - b0 < 8 || b3 - b1 < 8) return std::nullopt;
    Image c = crop(img, b0, b1, b2, b3);
    auto [tw, th] = thumbnail_size(c.w, c.h, max_side, max_side);
    c = resize(c, tw, th);
    return jpeg_encode(c, quality);
}

std::optional<std::string> plate_crop(const std::string& jpeg, const BBox& p, int quality, int min_w) {
    Image img;
    if (!jpeg_decode(jpeg, img)) return std::nullopt;
    int w = img.w, h = img.h;
    if (p.w <= 0 || p.h <= 0) return std::nullopt;
    double mx = p.w * 1.0, my = p.h * 1.6;
    int b0 = static_cast<int>(std::max(0.0, p.x - mx) * w), b1 = static_cast<int>(std::max(0.0, p.y - my) * h);
    int b2 = static_cast<int>(std::min(1.0, p.x + p.w + mx) * w), b3 = static_cast<int>(std::min(1.0, p.y + p.h + my) * h);
    if (b2 - b0 < 8 || b3 - b1 < 8) return std::nullopt;
    Image c = crop(img, b0, b1, b2, b3);
    if (c.w < min_w) {
        double s = static_cast<double>(min_w) / c.w;
        c = resize(c, min_w, std::max(1, static_cast<int>(c.h * s)));
    }
    return jpeg_encode(c, quality);
}

std::optional<std::string> shot_image(const std::string& jpeg, const std::optional<std::string>& lab, int quality,
                                      int max_side) {
    Image c;
    if (!jpeg_decode(jpeg, c) || c.w < 8 || c.h < 8) return std::nullopt;
    auto [tw, th] = thumbnail_size(c.w, c.h, max_side, max_side);
    if (tw != c.w || th != c.h) c = resize(c, tw, th);
    if (lab && !lab->empty()) {
        auto font = Font::load_default();
        if (font) font->draw(c, 4, 4, *lab, std::max(12, c.h / 22), WHITE, 2, BLACK);
    }
    return jpeg_encode(c, quality);
}

std::optional<std::string> object_crop(const std::string& jpeg, const BBox& bb, const std::optional<std::string>& lab,
                                       int quality, int max_side) {
    Image img;
    if (!jpeg_decode(jpeg, img)) return std::nullopt;
    int w = img.w, h = img.h;
    if (bb.w <= 0 || bb.h <= 0) return std::nullopt;
    int b0 = static_cast<int>(std::max(0.0, bb.x - bb.w * 0.15) * w), b1 = static_cast<int>(std::max(0.0, bb.y - bb.h * 0.08) * h);
    int b2 = static_cast<int>(std::min(1.0, bb.x + bb.w * 1.15) * w), b3 = static_cast<int>(std::min(1.0, bb.y + bb.h * 1.08) * h);
    if (b2 - b0 < 8 || b3 - b1 < 8) return std::nullopt;
    Image c = crop(img, b0, b1, b2, b3);
    auto [tw, th] = thumbnail_size(c.w, c.h, max_side, max_side);
    c = resize(c, tw, th);
    if (lab && !lab->empty()) {
        auto font = Font::load_default();
        if (font) font->draw(c, 4, 4, *lab, std::max(12, c.h / 22), WHITE, 2, BLACK);
    }
    return jpeg_encode(c, quality);
}

}  // namespace aibox
