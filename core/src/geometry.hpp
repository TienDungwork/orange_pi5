// Normalised-coordinate geometry shared by the rules (port of runner/aibox_runner/geometry.py).
#pragma once

#include <optional>
#include <utility>
#include <vector>

#include "util.hpp"

namespace aibox {

struct Point {
    double x = 0, y = 0;
    bool operator==(const Point& o) const { return x == o.x && y == o.y; }
};
using Polygon = std::vector<Point>;
using Line = std::pair<Point, Point>;

// [{x,y}, ...] | [[x,y], ...] | {"points"/"polygon"/"line"/"pointPolygon": [...], width, height} -> clamped points
// (finite vertices only, at most MAX_POINTS)
constexpr size_t MAX_POINTS = 256;
std::vector<Point> to_points(const json& raw);
std::optional<Polygon> polygon_or_none(const json& raw);
std::optional<Line> line_or_none(const json& raw);
// ray casting; no polygon = whole frame; points within 1e-3 of an edge count as inside
bool in_polygon(Point pt, const std::optional<Polygon>& poly);
double side(const Line& line, Point p);
// distance from p to the segment of the line (frame units)
double distance_to_segment(const Line& line, Point p);
// "a_to_b" | "b_to_a" | "" (not crossed)
std::string crossed(const Line& line, Point prev, Point cur);
json points_json(const std::vector<Point>& pts);

}  // namespace aibox
