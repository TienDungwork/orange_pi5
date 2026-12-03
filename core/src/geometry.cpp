#include "geometry.hpp"

#include <algorithm>
#include <cmath>

namespace aibox {

std::vector<Point> to_points(const json& raw_in) {
    json width, height;
    const json* raw = &raw_in;
    json picked;
    if (raw_in.is_object()) {
        width = get_or_null(raw_in, "width");
        height = get_or_null(raw_in, "height");
        for (const char* k : {"points", "polygon", "line", "pointPolygon"}) {
            json v = get_or_null(raw_in, k);
            if (py_truthy(v)) {
                picked = v;
                break;
            }
            picked = v;  // `a or b or c or d` evaluates to the last operand when none is truthy
        }
        raw = &picked;
    }
    std::vector<Point> pts;
    if (!raw->is_array()) return pts;
    for (const json& p : *raw) {
        json x, y;
        if (p.is_object()) {
            x = get_or_null(p, "x");
            y = get_or_null(p, "y");
        } else if (p.is_array() && p.size() >= 2) {
            x = p[0];
            y = p[1];
        } else {
            continue;
        }
        auto fx = py_float(x), fy = py_float(y);
        // bounds (C3): a NaN / inf vertex ("nan" in a config) is dropped, at most MAX_POINTS vertices are kept (a
        // zone is drawn by hand; a pasted 1e6-point polygon would cost O(n) per box per frame)
        if (!fx || !fy || !std::isfinite(*fx) || !std::isfinite(*fy)) continue;
        pts.push_back({*fx, *fy});
        if (pts.size() >= MAX_POINTS) break;
    }
    if (py_truthy(width) && py_truthy(height)) {
        bool pixels = std::any_of(pts.begin(), pts.end(), [](const Point& p) { return p.x > 1.0 || p.y > 1.0; });
        double fw = py_float(width).value_or(0.0), fh = py_float(height).value_or(0.0);
        if (pixels && fw != 0 && fh != 0)
            for (auto& p : pts) p = {p.x / fw, p.y / fh};
    }
    for (auto& p : pts) p = {std::min(std::max(p.x, 0.0), 1.0), std::min(std::max(p.y, 0.0), 1.0)};
    return pts;
}

std::optional<Polygon> polygon_or_none(const json& raw) {
    auto pts = to_points(raw);
    if (pts.size() < 3) return std::nullopt;
    return pts;
}

std::optional<Line> line_or_none(const json& raw) {
    auto pts = to_points(raw);
    if (pts.size() < 2 || pts[0] == pts[1]) return std::nullopt;
    return Line{pts[0], pts[1]};
}

static double dist_to_segment(Point p, Point a, Point b) {
    double dx = b.x - a.x, dy = b.y - a.y;
    double L = dx * dx + dy * dy;
    double t = L == 0 ? 0.0 : std::max(0.0, std::min(1.0, ((p.x - a.x) * dx + (p.y - a.y) * dy) / L));
    double cx = a.x + t * dx, cy = a.y + t * dy;
    return std::sqrt((p.x - cx) * (p.x - cx) + (p.y - cy) * (p.y - cy));
}

bool in_polygon(Point pt, const std::optional<Polygon>& poly) {
    if (!poly || poly->empty()) return true;
    const Polygon& P = *poly;
    bool inside = false;
    size_t n = P.size();
    size_t j = n - 1;
    for (size_t i = 0; i < n; ++i) {
        const Point &pi = P[i], &pj = P[j];
        if ((pi.y > pt.y) != (pj.y > pt.y)) {
            double xin = (pj.x - pi.x) * (pt.y - pi.y) / (pj.y - pi.y) + pi.x;
            if (pt.x < xin) inside = !inside;
        }
        j = i;
    }
    if (inside) return true;
    for (size_t i = 0; i < n; ++i)
        if (dist_to_segment(pt, P[i], P[(i + 1) % n]) < 1e-3) return true;
    return false;
}

double side(const Line& line, Point p) {
    const Point &a = line.first, &b = line.second;
    return (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
}

double distance_to_segment(const Line& line, Point p) {
    const Point &a = line.first, &b = line.second;
    const double dx = b.x - a.x, dy = b.y - a.y, len2 = dx * dx + dy * dy;
    double t = len2 > 0 ? ((p.x - a.x) * dx + (p.y - a.y) * dy) / len2 : 0.0;
    t = std::clamp(t, 0.0, 1.0);
    return std::hypot(p.x - (a.x + t * dx), p.y - (a.y + t * dy));
}

static double orient(Point a, Point b, Point c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }

static bool segments_intersect(Point p1, Point p2, Point q1, Point q2) {
    double d1 = orient(q1, q2, p1), d2 = orient(q1, q2, p2);
    double d3 = orient(p1, p2, q1), d4 = orient(p1, p2, q2);
    return ((d1 > 0) != (d2 > 0)) && d1 != 0 && d2 != 0 && ((d3 > 0) != (d4 > 0) || d3 == 0 || d4 == 0);
}

std::string crossed(const Line& line, Point prev, Point cur) {
    if (!segments_intersect(prev, cur, line.first, line.second)) return "";
    return (side(line, prev) < 0 && 0 < side(line, cur)) ? "a_to_b" : "b_to_a";
}

json points_json(const std::vector<Point>& pts) {
    json out = json::array();
    for (const auto& p : pts) out.push_back({{"x", py_round(p.x, 5)}, {"y", py_round(p.y, 5)}});
    return out;
}

}  // namespace aibox
