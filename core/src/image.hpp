// RGB images for event snapshots: JPEG decode/encode (libturbojpeg when available, else stb_image /
// stb_image_write), resizing, simple drawing and TrueType text (stb_truetype; Vietnamese needs a font with the Latin
// Extended Additional block, e.g. DejaVuSans-Bold.ttf). Text is optional: without a font file, labels get their
// background box but no glyphs.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace aibox {

struct Rgb {
    uint8_t r = 0, g = 0, b = 0;
};

constexpr int MAX_IMAGE_SIDE = 16384;  // decoded snapshots / drawn images larger than this are refused

struct Image {
    int w = 0, h = 0;
    std::vector<uint8_t> px;  // RGB, row-major
    Image() = default;
    Image(int w_, int h_, Rgb fill = {});
    bool empty() const { return w <= 0 || h <= 0; }
    uint8_t* at(int x, int y) { return &px[(static_cast<size_t>(y) * w + x) * 3]; }
    const uint8_t* at(int x, int y) const { return &px[(static_cast<size_t>(y) * w + x) * 3]; }
    Rgb get(int x, int y) const {
        const uint8_t* p = at(x, y);
        return {p[0], p[1], p[2]};
    }
};

bool jpeg_decode(const std::string& data, Image& out);
std::string jpeg_encode(const Image& img, int quality);
const char* jpeg_backend();

Image crop(const Image& img, int x0, int y0, int x1, int y1);  // [x0, x1) x [y0, y1), clamped
Image resize(const Image& img, int nw, int nh);                // area average when shrinking, bilinear when growing
// PIL Image.thumbnail((max_w, max_h)) size rule (keeps the aspect ratio; never enlarges)
std::pair<int, int> thumbnail_size(int w, int h, int max_w, int max_h);

// drawing (PIL ImageDraw semantics where it matters: inclusive rectangles, `width` drawn inwards)
void fill_rect(Image& img, int x0, int y0, int x1, int y1, Rgb c);
void draw_rect(Image& img, int x0, int y0, int x1, int y1, Rgb c, int width);
void draw_line(Image& img, int x0, int y0, int x1, int y1, Rgb c, int width);
void fill_polygon_alpha(Image& img, const std::vector<std::pair<int, int>>& pts, Rgb c, int alpha);
void fill_ellipse(Image& img, int x0, int y0, int x1, int y1, Rgb fill, std::optional<Rgb> outline);

class Font {
public:
    // first readable candidate (AIBOX_FONT env, DejaVu, Noto); nullptr when none
    static std::shared_ptr<Font> load_default();
    static std::shared_ptr<Font> load(const std::string& path);
    // ink box of `text` drawn at the origin with the top of the line at y=0 (PIL textbbox, anchor "la")
    void text_bbox(const std::string& text, int size, int& l, int& t, int& r, int& b) const;
    // draw with the top-left of the line box at (x, y); optional outline (stroke) of `stroke` px
    void draw(Image& img, int x, int y, const std::string& text, int size, Rgb fill, int stroke = 0,
              Rgb stroke_fill = {}) const;

private:
    std::string data_;
    std::shared_ptr<void> info_;
};

}  // namespace aibox
