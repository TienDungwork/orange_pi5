#include "violation_logic.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

namespace aibox {
namespace aioc {

// ------------------------------------------------------------------ direction lines
namespace {
bool opposite(double a, double b) { return a != 0.0 && b != 0.0 && (a > 0.0) != (b > 0.0); }

bool sameLine(const DirectionLine& a, const DirectionLine& b) {
    return a.name == b.name && a.p1 == b.p1 && a.p2 == b.p2 && a.has_direction == b.has_direction &&
           a.positive_side == b.positive_side && a.normalized == b.normalized;
}
}  // namespace

double cross(const Point& o, const Point& a, const Point& b) { return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x); }

DirectionLine makeDirectionLine(std::string name, const Point& p1, const Point& p2, const std::optional<Point>& arrow,
                                bool has_direction) {
    DirectionLine line;
    line.name = std::move(name);
    line.p1 = p1;
    line.p2 = p2;
    line.has_direction = has_direction && arrow.has_value();
    if (!line.has_direction) return line;
    const double s = cross(p1, p2, *arrow);
    if (s == 0.0) {
        line.has_direction = false;
        return line;
    }
    line.positive_side = s > 0.0 ? 1 : -1;
    return line;
}

bool crossesLine(const DirectionLine& line, const Point& prev, const Point& curr) {
    const double d1 = cross(line.p1, line.p2, prev);
    const double d2 = cross(line.p1, line.p2, curr);
    if (!opposite(d1, d2)) return false;
    if (!opposite(cross(prev, curr, line.p1), cross(prev, curr, line.p2))) return false;
    return !line.has_direction || (d2 > 0.0 ? 1 : -1) == line.positive_side;
}

bool isInOut(const std::string& label) { return label == kIn || label == kOut; }

void DirectionTracker::setLines(std::vector<DirectionLine> lines) {
    std::vector<DirectionLine> next;
    for (DirectionLine& l : lines)
        if (isInOut(l.name) && l.has_direction) next.push_back(std::move(l));
    if (next.size() == raw_lines_.size()) {
        bool unchanged = true;
        for (size_t i = 0; i < next.size() && unchanged; ++i) unchanged = sameLine(next[i], raw_lines_[i]);
        if (unchanged) return;
    }
    raw_lines_ = std::move(next);
    lines_.clear();
    frame_w_ = frame_h_ = 0.0;
    for (auto& kv : tracks_) kv.second.crossed.clear();
}

void DirectionTracker::scaleLines(double frame_w, double frame_h) {
    if (frame_w == frame_w_ && frame_h == frame_h_ && lines_.size() == raw_lines_.size()) return;
    frame_w_ = frame_w;
    frame_h_ = frame_h;
    lines_ = raw_lines_;
    for (DirectionLine& l : lines_) {
        if (l.normalized) continue;
        l.p1 = {l.p1.x / frame_w, l.p1.y / frame_h};
        l.p2 = {l.p2.x / frame_w, l.p2.y / frame_h};
        l.normalized = true;
    }
}

void DirectionTracker::update(uint64_t track_id, const Point& anchor_px, double frame_w, double frame_h, double now_s) {
    if (!hasLines() || frame_w <= 0.0 || frame_h <= 0.0) return;
    Motion& m = tracks_[track_id];
    const double prev_seen_s = m.last_seen_s;
    m.last_seen_s = now_s;
    scaleLines(frame_w, frame_h);
    const Point pt{anchor_px.x / frame_w, anchor_px.y / frame_h};
    if (!m.has_point) {
        m.has_point = true;
        m.point = pt;
        return;
    }
    const double dx = pt.x - m.point.x, dy = pt.y - m.point.y;
    if (now_s - prev_seen_s > kStaleS || std::hypot(dx, dy) > kMaxStep) {
        m.crossed.clear();
        m.point = pt;
        return;
    }
    if (std::fabs(dx) < kMinStep && std::fabs(dy) < kMinStep) return;
    const Point prev = m.point;
    m.point = pt;
    for (const DirectionLine& l : lines_)
        if (crossesLine(l, prev, pt)) {
            m.crossed = l.name;
            return;
        }
}

std::string DirectionTracker::directionOf(uint64_t track_id) const {
    if (!hasLines()) return {};
    auto it = tracks_.find(track_id);
    if (it == tracks_.end() || !isInOut(it->second.crossed)) return {};
    return it->second.crossed;
}

size_t DirectionTracker::cleanup(double now_s) {
    size_t removed = 0;
    for (auto it = tracks_.begin(); it != tracks_.end();) {
        if (now_s - it->second.last_seen_s > kIdleEraseS) {
            it = tracks_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    return removed;
}

// ------------------------------------------------------------------ lane rules (wrong way)
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kMinDt = 1e-9;

double median(std::vector<double>* values) {
    const size_t n = values->size();
    const auto mid = values->begin() + static_cast<std::ptrdiff_t>(n / 2);
    std::nth_element(values->begin(), mid, values->end());
    const double hi = *mid;
    if (n % 2 == 1) return hi;
    return 0.5 * (hi + *std::max_element(values->begin(), mid));
}

void resetCandidates(LaneState* s) {
    for (LaneState::Way& w : s->ways) w.streak_since = -1.0;
}

void resetEvidence(LaneState* s) {
    s->trajectory.clear();
    s->has_anchor = false;
    s->visible_since = -1.0;
    resetCandidates(s);
    for (LaneState::Way& w : s->ways) w.crossed_at = -1.0;
}

bool truncated(const Box& b, double w, double h, double margin) {
    return b.x1 <= margin || b.y1 <= margin || b.x2 >= w - margin || b.y2 >= h - margin;
}

void updatePending(const LaneRuleConfig& cfg, double t, LaneState* s) {
    bool pending = false;
    if (!s->wrong_way)
        for (const LaneState::Way& w : s->ways)
            if (w.streak_since >= 0.0 || (w.crossed_at >= 0.0 && t - w.crossed_at <= cfg.cross_window_s)) {
                pending = true;
                break;
            }
    s->pending = pending;
}

void updateWrongWay(const LaneRuleConfig& cfg, const LaneGeometry& geo, const Box& box, double frame_h, double t,
                    LaneState* s) {
    const std::deque<TimedPoint>& traj = s->trajectory;
    Point v;
    bool moving = traj.size() >= static_cast<size_t>(cfg.min_history) &&
                  medianVelocity(traj, static_cast<size_t>(cfg.history_k), &v);
    double speed = 0.0;
    if (moving) {
        speed = std::hypot(v.x, v.y);
        const size_t recent = std::min(traj.size(), static_cast<size_t>(std::max(cfg.history_k, 2)));
        const Point& first = traj[traj.size() - recent].p;
        const Point& last = traj.back().p;
        const double floor = std::max(cfg.min_displacement * frame_h, cfg.min_displacement_bbox_ratio * box.width());
        moving = speed >= cfg.min_speed * frame_h && speed > 0.0 && std::hypot(last.x - first.x, last.y - first.y) >= floor;
    }
    const double min_cos = -std::cos(cfg.wrong_way_min_angle_deg * kPi / 180.0);
    for (size_t i = 0; i < geo.reverse.size(); ++i) {
        LaneState::Way& w = s->ways[i];
        const Point& a = geo.reverse[i].arrow;
        if (!moving || (v.x * a.x + v.y * a.y) / speed < min_cos) {
            w.streak_since = -1.0;
            continue;
        }
        if (w.streak_since < 0.0) w.streak_since = t;
        if (t - w.streak_since >= cfg.wrong_way_min_s && w.crossed_at >= 0.0 && t - w.crossed_at <= cfg.cross_window_s) {
            s->wrong_way = true;
            return;
        }
    }
}
}  // namespace

LaneGeometry buildLaneGeometry(const std::vector<DirectionLine>& reverse_lines, double frame_w, double frame_h) {
    LaneGeometry geo;
    for (const DirectionLine& src : reverse_lines) {
        if (!src.has_direction) continue;
        ReverseLine rev;
        rev.line = src;
        if (src.normalized) {
            rev.line.p1 = {src.p1.x * frame_w, src.p1.y * frame_h};
            rev.line.p2 = {src.p2.x * frame_w, src.p2.y * frame_h};
        }
        rev.line.normalized = false;
        const double dx = rev.line.p2.x - rev.line.p1.x, dy = rev.line.p2.y - rev.line.p1.y;
        const double len = std::hypot(dx, dy);
        if (len <= 0.0) continue;
        rev.arrow = {src.positive_side * -dy / len, src.positive_side * dx / len};
        geo.reverse.push_back(std::move(rev));
    }
    return geo;
}

bool medianVelocity(const std::deque<TimedPoint>& trajectory, size_t k, Point* velocity) {
    const size_t n = std::min(trajectory.size(), std::max<size_t>(k, 2));
    if (n < 2) return false;
    std::vector<double> vx, vy;
    for (size_t i = trajectory.size() - n; i + 1 < trajectory.size(); ++i) {
        const TimedPoint& a = trajectory[i];
        for (size_t j = i + 1; j < trajectory.size(); ++j) {
            const TimedPoint& b = trajectory[j];
            const double dt = b.t - a.t;
            if (dt <= kMinDt) continue;
            vx.push_back((b.p.x - a.p.x) / dt);
            vy.push_back((b.p.y - a.p.y) / dt);
        }
    }
    if (vx.empty()) return false;
    *velocity = {median(&vx), median(&vy)};
    return std::isfinite(velocity->x) && std::isfinite(velocity->y);
}

void updateLane(const LaneRuleConfig& cfg, const LaneGeometry& geo, const Box& box, double frame_w, double frame_h,
                double t, LaneState* s) {
    if (s->ways.size() != geo.reverse.size()) s->ways.assign(geo.reverse.size(), {});
    if (s->last_t >= 0.0) {
        if (t == s->last_t) return;
        if (t < s->last_t || t - s->last_t > cfg.max_gap_s) resetEvidence(s);
    }
    s->last_t = t;
    if (truncated(box, frame_w, frame_h, cfg.border_margin * frame_h)) {
        s->trajectory.clear();
        s->has_anchor = false;
        s->visible_since = -1.0;
        resetCandidates(s);
        updatePending(cfg, t, s);
        return;
    }
    const Point bottom{0.5 * (box.x1 + box.x2), box.y2};
    if (s->has_anchor)
        for (size_t i = 0; i < geo.reverse.size(); ++i)
            if (crossesLine(geo.reverse[i].line, s->anchor, bottom)) s->ways[i].crossed_at = t;
    s->anchor = bottom;
    s->has_anchor = true;
    if (s->visible_since < 0.0) s->visible_since = t;
    if (t - s->visible_since < cfg.entry_warmup_s) {
        resetCandidates(s);
        updatePending(cfg, t, s);
        return;
    }
    s->trajectory.push_back({t, bottom});
    while (s->trajectory.size() > static_cast<size_t>(cfg.max_history)) s->trajectory.pop_front();
    if (!s->wrong_way && !geo.reverse.empty()) updateWrongWay(cfg, geo, box, frame_h, t, s);
    updatePending(cfg, t, s);
}

// ------------------------------------------------------------------ riders
namespace {
double box_iou(const Box& a, const Box& b) {
    const double w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
    const double h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
    if (w <= 0.0 || h <= 0.0) return 0.0;
    const double inter = w * h;
    return inter / (a.width() * a.height() + b.width() * b.height() - inter);
}

constexpr size_t kMaxCandidates = 16;

bool chained(const Box& a, const Box& b) {
    const double dy = std::abs((a.y1 + a.y2) - (b.y1 + b.y2)) * 0.5;
    const double dx = std::abs((a.x1 + a.x2) - (b.x1 + b.x2)) * 0.5;
    return dy <= kRiderChainDy * std::max(a.height(), b.height()) && dx <= kRiderChainDx * std::max(a.width(), b.width());
}
}  // namespace

double riderScore(const HeadDet& head, const Box& vehicle, size_t vehicle_index) {
    const double w = vehicle.width(), h = vehicle.height();
    if (w <= 0.0 || h <= 0.0) return -1.0;
    const double hx = (head.box.x1 + head.box.x2) * 0.5, hy = (head.box.y1 + head.box.y2) * 0.5;
    const double mx = w * kRiderBoxMargin, my = h * kRiderBoxMargin;
    if (hx < vehicle.x1 - mx || hx > vehicle.x2 + mx || hy < vehicle.y1 - my || hy > vehicle.y2 + my) return -1.0;
    const double dx = std::abs(hx - (vehicle.x1 + vehicle.x2) * 0.5) / w;
    const double dy = ((vehicle.y1 + vehicle.y2) * 0.5 - hy) / h;
    if (dx > kRiderMaxDx || dy < kRiderMinDy || dy > kRiderMaxDy) return -1.0;
    constexpr double kDySpan = std::max(kRiderPreferDy - kRiderMinDy, kRiderMaxDy - kRiderPreferDy);
    const double dx_score = 1.0 - dx / kRiderMaxDx;
    const double dy_score = std::clamp(1.0 - std::abs(dy - kRiderPreferDy) / kDySpan, 0.0, 1.0);
    const bool from_crop = std::find(head.sources.begin(), head.sources.end(), vehicle_index) != head.sources.end();
    return kRiderMotionNeutral + kRiderWeightDx * dx_score + kRiderWeightDy * dy_score +
           (from_crop ? kRiderWeightSource : 0.0) + kRiderWeightConf * std::clamp(head.conf, 0.0, 1.0);
}

void dedupHeads(std::vector<HeadDet>* heads) {
    std::vector<HeadDet>& hs = *heads;
    for (size_t i = 0; i < hs.size(); ++i) {
        for (size_t j = i + 1; j < hs.size();) {
            if (box_iou(hs[i].box, hs[j].box) < kRiderDedupIou) {
                ++j;
                continue;
            }
            HeadDet& keep = hs[i];
            HeadDet& drop = hs[j];
            if (drop.conf > keep.conf) {
                keep.box = drop.box;
                keep.conf = drop.conf;
                keep.no_helmet = drop.no_helmet;
                keep.certain = drop.certain;
            }
            for (size_t src : drop.sources)
                if (std::find(keep.sources.begin(), keep.sources.end(), src) == keep.sources.end()) keep.sources.push_back(src);
            if (j + 1 != hs.size()) drop = std::move(hs.back());
            hs.pop_back();
        }
    }
}

void assignHeads(const std::vector<HeadDet>& heads, const std::vector<Box>& vehicles, std::vector<int>* owner) {
    owner->assign(heads.size(), -1);
    for (size_t i = 0; i < heads.size(); ++i) {
        double best = -1.0, second = -1.0;
        int best_idx = -1;
        for (size_t v = 0; v < vehicles.size(); ++v) {
            const double score = riderScore(heads[i], vehicles[v], v);
            if (score > best) {
                second = best;
                best = score;
                best_idx = static_cast<int>(v);
            } else if (score > second) {
                second = score;
            }
        }
        if (best_idx < 0 || best < kRiderMinScore) continue;
        if (second >= 0.0 && best - second < kRiderMinMargin) continue;
        (*owner)[i] = best_idx;
    }
}

bool vehicleOverlapped(const std::vector<Box>& vehicles, size_t index) {
    const Box& v = vehicles[index];
    const double area = v.width() * v.height();
    if (area <= 0.0) return false;
    for (size_t u = 0; u < vehicles.size(); ++u) {
        if (u == index) continue;
        const Box& o = vehicles[u];
        const double w = std::min(v.x2, o.x2) - std::max(v.x1, o.x1);
        const double h = std::min(v.y2, o.y2) - std::max(v.y1, o.y1);
        if (w <= 0.0 || h <= 0.0) continue;
        const double inter = w * h, other = o.width() * o.height();
        if (inter >= kRiderOverlapSelf * area || (other > 0.0 && inter >= kRiderOverlapOther * other)) return true;
    }
    return false;
}

RiderCount countRiders(const std::vector<HeadDet>& heads, const std::vector<int>& owner, size_t vehicle,
                       bool overlapped, const Box& vehicle_box) {
    RiderCount out;
    out.clean = !overlapped;
    const int self = static_cast<int>(vehicle);
    std::array<size_t, kMaxCandidates> cand{};
    size_t n = 0;
    for (size_t i = 0; i < heads.size(); ++i) {
        if (owner[i] == self) {
            if (heads[i].box.y1 <= vehicle_box.y1 + kRiderTopCutPx ||
                heads[i].box.width() > kRiderMaxHeadAspect * heads[i].box.height()) {
                out.clean = false;
                continue;
            }
            if (n == kMaxCandidates) {
                out.clean = false;
                continue;
            }
            cand[n++] = i;
        } else if (owner[i] < 0 &&
                   std::find(heads[i].sources.begin(), heads[i].sources.end(), vehicle) != heads[i].sources.end()) {
            out.clean = false;
        }
    }
    if (n == 0) return out;
    std::array<double, kMaxCandidates> h{};
    for (size_t k = 0; k < n; ++k) h[k] = heads[cand[k]].box.height();
    std::nth_element(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(n / 2), h.begin() + static_cast<std::ptrdiff_t>(n));
    const double med = h[n / 2];
    size_t kept = 0;
    for (size_t k = 0; k < n; ++k) {
        const double hk = heads[cand[k]].box.height();
        if (hk >= kRiderSizeMin * med && hk <= kRiderSizeMax * med)
            cand[kept++] = cand[k];
        else
            out.clean = false;
    }
    n = kept;
    std::array<size_t, kMaxCandidates> comp{};
    for (size_t k = 0; k < n; ++k) comp[k] = k;
    for (bool merged = true; merged;) {
        merged = false;
        for (size_t k = 0; k < n; ++k)
            for (size_t j = k + 1; j < n; ++j) {
                if (comp[k] == comp[j] || !chained(heads[cand[k]].box, heads[cand[j]].box)) continue;
                const size_t from = std::max(comp[k], comp[j]), to = std::min(comp[k], comp[j]);
                for (size_t m = 0; m < n; ++m)
                    if (comp[m] == from) comp[m] = to;
                merged = true;
            }
    }
    std::array<size_t, kMaxCandidates> size{};
    std::array<double, kMaxCandidates> lowest{};
    for (size_t k = 0; k < n; ++k) {
        ++size[comp[k]];
        lowest[comp[k]] = std::max(lowest[comp[k]], heads[cand[k]].box.y2);
    }
    size_t best = comp[0];
    for (size_t k = 0; k < n; ++k) {
        const size_t c = comp[k];
        if (size[c] > size[best] || (size[c] == size[best] && lowest[c] > lowest[best])) best = c;
    }
    const size_t chain = size[best];
    int certain = 0;
    for (size_t k = 0; k < n; ++k)
        if (comp[k] == best && heads[cand[k]].certain) ++certain;
    if (chain < n) out.clean = false;
    out.people = static_cast<int>(chain);
    if (out.people >= kRiderOverloadCount && certain < kRiderOverloadCount) out.clean = false;
    return out;
}

void RiderVote::add(const RiderCount& count, bool no_helmet, double box_h) {
    if (decided_ || count.people <= 0) return;
    const Obs obs{count.people, count.clean ? count.people : std::min(count.people, kRiderMaxLegal), no_helmet, box_h};
    if (size_ < kVoteSamples) {
        obs_[size_++] = obs;
        return;
    }
    Obs* smallest = &obs_[0];
    for (size_t i = 1; i < size_; ++i)
        if (obs_[i].box_h < smallest->box_h) smallest = &obs_[i];
    if (box_h > smallest->box_h) *smallest = obs;
}

void RiderVote::finish() {
    if (!decided_) decide();
}

void RiderVote::decide() {
    decided_ = true;
    if (size_ < kVoteMinSamples) return;
    size_t over = 0, nh = 0;
    for (size_t i = 0; i < size_; ++i) {
        over += obs_[i].vote >= kRiderOverloadCount ? 1 : 0;
        nh += obs_[i].no_helmet ? 1 : 0;
    }
    overload_ = 2 * over > size_;
    no_helmet_ = 2 * nh > size_;
}

bool RiderVote::suspect() const {
    if (decided_) return false;
    for (size_t i = 0; i < size_; ++i)
        if (obs_[i].vote >= kRiderOverloadCount || obs_[i].no_helmet) return true;
    return false;
}

RiderState RiderVote::state() const {
    if (overload_) return RiderState::kOverload;
    if (!decided_ && size_ < kVoteMinSamples) return RiderState::kWarmup;
    for (size_t i = 0; i < size_; ++i)
        if (obs_[i].vote >= kRiderOverloadCount) return RiderState::kSuspect;
    return RiderState::kNormal;
}

int RiderVote::stableCount() const {
    const auto key = [this](int vote) {
        if (overload_) return vote >= kRiderOverloadCount ? vote : 0;
        return decided_ ? std::min(vote, kRiderMaxLegal) : vote;
    };
    int best = 0;
    size_t best_n = 0;
    for (size_t i = 0; i < size_; ++i) {
        const int v = key(obs_[i].vote);
        if (v == 0) continue;
        size_t n = 0;
        for (size_t j = 0; j < size_; ++j) n += key(obs_[j].vote) == v ? 1 : 0;
        if (n > best_n || (n == best_n && v < best)) {
            best = v;
            best_n = n;
        }
    }
    return best;
}

std::string RiderVote::trace() const {
    std::string out = "[";
    for (size_t i = 0; i < size_; ++i) {
        if (i > 0) out += ' ';
        out += std::to_string(obs_[i].count);
        if (obs_[i].vote != obs_[i].count) out += '*';
        if (obs_[i].no_helmet) out += 'n';
    }
    return out + ']';
}

// ------------------------------------------------------------------ policy / tracker
std::vector<std::string> evaluate(const ViolationPolicy& policy, const TrackFacts& facts) {
    std::vector<std::string> codes;
    if (facts.vehicle_cls == kClassMotorbike) {
        if (facts.no_helmet && policy.allows(kNoHelmet)) codes.push_back(kNoHelmet);
        if (facts.overload && policy.allows(kOverloadPassenger)) codes.push_back(kOverloadPassenger);
    }
    if (facts.wrong_way && policy.allows(kWrongWay)) codes.push_back(kWrongWay);
    return codes;
}

int ViolationTracker::votedClassOf(const std::vector<ClassVote>& votes) {
    const ClassVote* best = nullptr;
    for (const ClassVote& v : votes)
        if (!best || v.votes > best->votes || (v.votes == best->votes && v.conf_sum > best->conf_sum)) best = &v;
    return best ? best->cls : -1;
}

void ViolationTracker::observe(uint64_t track_id, int cls, double conf, double now_s) {
    Track& t = tracks_[track_id];
    t.last_seen_s = now_s;
    if (cls < 0) return;
    ++t.frames;
    auto it = std::find_if(t.votes.begin(), t.votes.end(), [cls](const ClassVote& v) { return v.cls == cls; });
    if (it == t.votes.end())
        t.votes.push_back(ClassVote{cls, 1, conf});
    else {
        ++it->votes;
        it->conf_sum += conf;
    }
    const int voted = votedClassOf(t.votes);
    if (voted != t.voted_cls) {
        t.voted_cls = voted;
        t.facts_changed = true;
    }
}

void ViolationTracker::syncLanes(const std::vector<DirectionLine>& reverse_lines, uint64_t lines_version,
                                 double frame_w, double frame_h) {
    if (lines_version == lines_version_ && frame_w == frame_w_ && frame_h == frame_h_) return;
    lines_version_ = lines_version;
    frame_w_ = frame_w;
    frame_h_ = frame_h;
    lane_geo_ = buildLaneGeometry(reverse_lines, frame_w, frame_h);
    for (auto& kv : tracks_) {
        LaneState fresh;
        fresh.wrong_way = kv.second.lane.wrong_way;
        kv.second.lane = std::move(fresh);
    }
}

void ViolationTracker::observeLane(uint64_t track_id, const Box& box, double now_s) {
    if (lane_geo_.empty() || !policy_) return;
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return;
    Track& t = it->second;
    const bool ww = t.lane.wrong_way;
    updateLane(policy_->lane, lane_geo_, box, frame_w_, frame_h_, now_s, &t.lane);
    if (t.lane.wrong_way != ww) t.facts_changed = true;
}

void ViolationTracker::markZone(uint64_t track_id, bool in_zone) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end() || !in_zone || it->second.entered_zone) return;
    it->second.entered_zone = true;
    it->second.facts_changed = true;
}

bool ViolationTracker::nearSample(uint64_t track_id, const Box& box, bool in_zone, double frame_w, double frame_h,
                                  double now_s) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return false;
    Track& t = it->second;
    markZone(track_id, in_zone);
    if (t.voted_cls != kClassMotorbike || t.frames < kMinVoteFrames) return false;
    if (t.riders.decided() || t.closed_at_s > 0.0) return false;
    if (box.x1 <= kFrameEdgePx || box.y1 <= kFrameEdgePx || box.x2 >= frame_w - kFrameEdgePx ||
        box.y2 >= frame_h - kFrameEdgePx)
        return false;
    const double h = t.smooth_h > 0.0 ? t.smooth_h + kNearSmoothAlpha * (box.height() - t.smooth_h) : box.height();
    t.smooth_h = h;
    t.max_h = std::max(t.max_h, h);
    if (h < kNearKeepRatio * t.max_h) {
        if (t.shrink_since_s == 0.0) t.shrink_since_s = now_s;
        if (t.helmet_requests > 0 && now_s - t.shrink_since_s >= kNearShrinkS) t.closed_at_s = now_s;
        return false;
    }
    t.shrink_since_s = 0.0;
    if (h < kNearMinHeightRatio * frame_h || t.helmet_requests >= kMaxHelmetRequests) return false;
    if (t.helmet_requests > 0 && now_s - t.sampled_at_s < kHelmetSampleIntervalS) return false;
    ++t.helmet_requests;
    t.sampled_at_s = now_s;
    return true;
}

void ViolationTracker::onSample(uint64_t track_id, double now_s) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return;
    ++it->second.helmet_requests;
    it->second.sampled_at_s = now_s;
}

void ViolationTracker::onWindowClosed(uint64_t track_id, double now_s) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end() || it->second.closed_at_s > 0.0) return;
    it->second.closed_at_s = now_s;
}

void ViolationTracker::observeHelmet(uint64_t track_id, bool no_helmet, const RiderCount& riders, double box_h) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return;
    ++it->second.helmet_samples;
    it->second.riders.add(riders, no_helmet, box_h);
    syncVote(&it->second);
}

void ViolationTracker::syncVote(Track* t) {
    const bool overload = t->riders.overload(), no_helmet = t->riders.noHelmet();
    if (overload == t->overload && no_helmet == t->no_helmet) return;
    t->overload = overload;
    t->no_helmet = no_helmet;
    t->facts_changed = true;
}

std::string ViolationTracker::riderTrace(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return "?";
    const Track& t = it->second;
    static constexpr const char* kStates[] = {"WARMUP", "NORMAL", "SUSPECT", "OVERLOAD"};
    char buf[128];
    std::snprintf(buf, sizeof(buf), "infer=%d proxy=%d %s%s riders=%d no_helmet=%d zone=%d hmax=%.0f ", t.helmet_samples,
                  t.helmet_requests, kStates[static_cast<int>(t.riders.state())], t.riders.decided() ? "(decided)" : "",
                  t.riders.stableCount(), t.no_helmet ? 1 : 0, t.entered_zone ? 1 : 0, t.max_h);
    return buf + t.riders.trace();
}

int ViolationTracker::votedClass(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    return it == tracks_.end() ? -1 : it->second.voted_cls;
}

bool ViolationTracker::enteredZone(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    return it != tracks_.end() && it->second.entered_zone;
}

bool ViolationTracker::riderPending(const Track& t, double now_s) {
    if (t.voted_cls != kClassMotorbike || t.helmet_requests == 0) return false;
    return !t.riders.decided() && now_s - t.last_seen_s <= kRiderGoneS;
}

double ViolationTracker::holdOf(const Track& t, double now_s) const {
    if (!policy_) return 0.0;
    double hold = 0.0;
    if (t.lane.pending && !t.lane.wrong_way && policy_->allows(kWrongWay)) hold = policy_->lane.emit_hold_s;
    if (riderPending(t, now_s) && (policy_->allows(kOverloadPassenger) || policy_->allows(kNoHelmet)))
        hold = std::max(hold, kRiderHoldS);
    return hold;
}

void ViolationTracker::collect(double now_s, std::vector<ViolationUpdate>* out, std::vector<uint64_t>* gone) {
    const uint64_t version = policy_ ? policy_->version : 0;
    for (auto it = tracks_.begin(); it != tracks_.end();) {
        Track& t = it->second;
        if (now_s - t.last_seen_s > kTrackIdleS) {
            if (gone) gone->push_back(it->first);
            it = tracks_.erase(it);
            continue;
        }
        const uint64_t track_id = it->first;
        ++it;
        if (!policy_ || t.frames < kMinVoteFrames) continue;
        if (t.helmet_requests > 0 && !t.riders.decided() &&
            ((t.closed_at_s > 0.0 && now_s - t.closed_at_s >= kNearSettleS) || now_s - t.last_seen_s > kRiderGoneS)) {
            t.riders.finish();
            syncVote(&t);
        }
        const double hold = holdOf(t, now_s);
        const bool want_shot =
            t.riders.suspect() && (policy_->allows(kOverloadPassenger) || policy_->allows(kNoHelmet));
        if (t.facts_changed || t.policy_version != version) {
            t.facts_changed = false;
            t.policy_version = version;
            TrackFacts facts;
            facts.vehicle_cls = t.voted_cls;
            facts.no_helmet = t.no_helmet && t.entered_zone;
            facts.overload = t.overload && t.entered_zone;
            facts.wrong_way = t.lane.wrong_way;
            std::vector<std::string> codes = evaluate(*policy_, facts);
            if (codes != t.codes) {
                t.codes = std::move(codes);
                t.hold_s = hold;
                t.put_at_s = now_s;
                t.want_shot = want_shot;
                ViolationUpdate u{track_id, t.codes, false, t.riders.stableCount(), t.hold_s, t.voted_cls, want_shot};
                out->push_back(std::move(u));
                continue;
            }
        }
        if (hold != t.hold_s || want_shot != t.want_shot || (!t.codes.empty() && now_s - t.put_at_s > kStoreRefreshS)) {
            t.hold_s = hold;
            t.want_shot = want_shot;
            t.put_at_s = now_s;
            ViolationUpdate u{track_id, t.codes, true, t.riders.stableCount(), t.hold_s, t.voted_cls, want_shot};
            out->push_back(std::move(u));
        }
    }
}

// ------------------------------------------------------------------ store
void ViolationStore::put(uint64_t track_id, std::vector<std::string> codes, double now_s, double hold_s, int riders,
                         bool want_shot) {
    auto sent = sent_.find(track_id);
    if (sent != sent_.end()) sent->second.plate.rider_count = riders;
    if (codes.empty() && hold_s <= 0.0 && !want_shot) {
        by_track_.erase(track_id);
        return;
    }
    const double until = hold_s > 0.0 ? now_s + hold_s : now_s;
    auto it = by_track_.find(track_id);
    if (it == by_track_.end()) {
        by_track_.emplace(track_id, Entry{std::move(codes), now_s, hold_s, until, riders, want_shot});
        return;
    }
    Entry& e = it->second;
    e.codes = std::move(codes);
    e.at_s = now_s;
    e.hold_s = hold_s;
    e.riders = riders;
    e.want_shot = want_shot;
    e.hold_until_s = std::min(e.hold_until_s, until);
}

double ViolationStore::holdOf(uint64_t track_id) const {
    auto it = by_track_.find(track_id);
    return it == by_track_.end() ? 0.0 : it->second.hold_s;
}

bool ViolationStore::holdReady(uint64_t track_id, double now_s) const {
    auto it = by_track_.find(track_id);
    return it == by_track_.end() || now_s >= it->second.hold_until_s;
}

bool ViolationStore::wantsShot(uint64_t track_id) const {
    auto it = by_track_.find(track_id);
    return it != by_track_.end() && it->second.want_shot;
}

bool ViolationStore::needsEvidence(uint64_t track_id) const {
    auto it = by_track_.find(track_id);
    return it != by_track_.end() && (it->second.want_shot || !it->second.codes.empty());
}

std::vector<std::string> ViolationStore::codesOf(uint64_t track_id) const {
    auto it = by_track_.find(track_id);
    return it == by_track_.end() ? std::vector<std::string>{} : it->second.codes;
}

int ViolationStore::ridersOf(uint64_t track_id) const {
    auto it = by_track_.find(track_id);
    if (it != by_track_.end()) return it->second.riders;
    auto sent = sent_.find(track_id);
    return sent == sent_.end() ? 0 : sent->second.plate.rider_count;
}

std::vector<std::string> ViolationStore::unsentCodes(uint64_t track_id) const {
    auto it = by_track_.find(track_id);
    if (it == by_track_.end()) return {};
    auto sent = sent_.find(track_id);
    std::vector<std::string> out;
    for (const std::string& c : it->second.codes) {
        if (sent != sent_.end() && std::find(sent->second.codes.begin(), sent->second.codes.end(), c) != sent->second.codes.end())
            continue;
        out.push_back(c);
    }
    return out;
}

bool ViolationStore::hasSentCode(uint64_t track_id) const {
    auto sent = sent_.find(track_id);
    return sent != sent_.end() && !sent->second.codes.empty();
}

std::vector<std::string> ViolationStore::claimPlate(const PlatePayload& plate, double now_s) {
    Sent& sent = sent_[plate.track_id];
    std::vector<std::string> codes;
    auto it = by_track_.find(plate.track_id);
    const int riders = it == by_track_.end() ? plate.rider_count : it->second.riders;
    if (it != by_track_.end())
        for (const std::string& c : it->second.codes) {
            if (std::find(sent.codes.begin(), sent.codes.end(), c) != sent.codes.end()) continue;
            codes.push_back(c);
            sent.codes.push_back(c);
        }
    sent.plate = plate;
    sent.plate.rider_count = riders;
    sent.has_plate = true;
    sent.at_s = now_s;
    return codes;
}

bool ViolationStore::claimLate(uint64_t track_id, const std::string& code, PlatePayload* plate) {
    auto it = sent_.find(track_id);
    if (it == sent_.end() || !it->second.has_plate) return false;
    std::vector<std::string>& codes = it->second.codes;
    if (std::find(codes.begin(), codes.end(), code) != codes.end()) return false;
    codes.push_back(code);
    *plate = it->second.plate;
    return true;
}

void ViolationStore::onTrackGone(uint64_t track_id) {
    auto sent = sent_.find(track_id);
    auto it = by_track_.find(track_id);
    if (it != by_track_.end()) {
        const bool all_sent = sent != sent_.end() &&
                              std::all_of(it->second.codes.begin(), it->second.codes.end(), [&](const std::string& c) {
                                  return std::find(sent->second.codes.begin(), sent->second.codes.end(), c) !=
                                         sent->second.codes.end();
                              });
        if (!all_sent) return;  // codes still waiting (plate event / parked)
        by_track_.erase(it);
    }
    if (sent != sent_.end() && sent->second.codes.empty()) sent_.erase(sent);
}

size_t ViolationStore::cleanup(double now_s) {
    size_t removed = 0;
    for (auto it = by_track_.begin(); it != by_track_.end();) {
        if (now_s - it->second.at_s > ttl_s_) {
            it = by_track_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    for (auto it = sent_.begin(); it != sent_.end();) {
        if (now_s - it->second.at_s > kSentTtlS)
            it = sent_.erase(it);
        else
            ++it;
    }
    return removed;
}

std::vector<uint64_t> ViolationStore::tracks() const {
    std::vector<uint64_t> out;
    for (const auto& kv : by_track_) out.push_back(kv.first);
    return out;
}

}  // namespace aioc
}  // namespace aibox
