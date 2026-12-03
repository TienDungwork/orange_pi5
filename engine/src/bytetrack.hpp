// ByteTrack, ported 1:1 from ultralytics/trackers/byte_tracker.py (+ KalmanFilterXYAH, matching.py)
// so the native pipeline tracks exactly like the Python benchmark. No external dependencies.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace bt {

// Track ids name one object in everything the box outputs, so integrations can key on them (Nx track ids): one
// counter for every tracker of the process (all cameras, models and classes - a car #5 and a motorbike #5 would be one
// Nx track), started from the wall clock in ms so a restarted engine / camera does not hand out the ids of the last
// run again (it uses fewer than one id per ms). Wraps every ~23 days, staying a positive int.
inline int next_track_id() {
    using namespace std::chrono;
    static std::atomic<uint64_t> next{static_cast<uint64_t>(
        duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count())};
    return 1 + static_cast<int>(next.fetch_add(1, std::memory_order_relaxed) % 2000000000ULL);
}

using Vec8 = std::array<double, 8>;
using Mat8 = std::array<double, 64>;
using Vec4 = std::array<double, 4>;

// ------------------------------------------------------------------ Kalman filter (x, y, aspect, h)
class KalmanFilterXYAH {
public:
    void initiate(const Vec4& m, Vec8& mean, Mat8& cov) const {
        for (int i = 0; i < 4; ++i) { mean[i] = m[i]; mean[i + 4] = 0.0; }
        const double h = m[3];
        const double sd[8] = {2 * wp_ * h, 2 * wp_ * h, 1e-2, 2 * wp_ * h,
                              10 * wv_ * h, 10 * wv_ * h, 1e-5, 10 * wv_ * h};
        cov.fill(0.0);
        for (int i = 0; i < 8; ++i) cov[i * 8 + i] = sd[i] * sd[i];
    }

    void predict(Vec8& mean, Mat8& cov) const {
        const double h = mean[3];
        const double sd[8] = {wp_ * h, wp_ * h, 1e-2, wp_ * h, wv_ * h, wv_ * h, 1e-5, wv_ * h};
        // mean = F mean (constant velocity, dt = 1)
        for (int i = 0; i < 4; ++i) mean[i] += mean[i + 4];
        // cov = F cov F^T + Q, F = [[I, I], [0, I]]
        Mat8 t{};
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) t[r * 8 + c] = cov[r * 8 + c] + (r < 4 ? cov[(r + 4) * 8 + c] : 0.0);
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) cov[r * 8 + c] = t[r * 8 + c] + (c < 4 ? t[r * 8 + c + 4] : 0.0);
        for (int i = 0; i < 8; ++i) cov[i * 8 + i] += sd[i] * sd[i];
    }

    void update(Vec8& mean, Mat8& cov, const Vec4& m) const {
        const double h = mean[3];
        const double sd[4] = {wp_ * h, wp_ * h, 1e-1, wp_ * h};
        // S = H cov H^T + R (top-left 4x4), PHt = cov H^T (8x4)
        double S[16], PHt[32];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) S[r * 4 + c] = cov[r * 8 + c] + (r == c ? sd[r] * sd[r] : 0.0);
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 4; ++c) PHt[r * 4 + c] = cov[r * 8 + c];
        // K = PHt S^-1 via Cholesky of S (symmetric positive definite)
        double L[16] = {0};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j <= i; ++j) {
                double s = S[i * 4 + j];
                for (int k = 0; k < j; ++k) s -= L[i * 4 + k] * L[j * 4 + k];
                L[i * 4 + j] = (i == j) ? std::sqrt(std::max(s, 1e-12)) : s / L[j * 4 + j];
            }
        double K[32];
        for (int r = 0; r < 8; ++r) {
            double y[4], x[4];
            for (int i = 0; i < 4; ++i) {  // L y = PHt[r]
                double s = PHt[r * 4 + i];
                for (int k = 0; k < i; ++k) s -= L[i * 4 + k] * y[k];
                y[i] = s / L[i * 4 + i];
            }
            for (int i = 3; i >= 0; --i) {  // L^T x = y
                double s = y[i];
                for (int k = i + 1; k < 4; ++k) s -= L[k * 4 + i] * x[k];
                x[i] = s / L[i * 4 + i];
            }
            for (int i = 0; i < 4; ++i) K[r * 4 + i] = x[i];
        }
        double innov[4];
        for (int i = 0; i < 4; ++i) innov[i] = m[i] - mean[i];
        for (int r = 0; r < 8; ++r) {
            double s = 0;
            for (int i = 0; i < 4; ++i) s += K[r * 4 + i] * innov[i];
            mean[r] += s;
        }
        // cov -= K S K^T
        double KS[32];
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 4; ++c) {
                double s = 0;
                for (int k = 0; k < 4; ++k) s += K[r * 4 + k] * S[k * 4 + c];
                KS[r * 4 + c] = s;
            }
        for (int r = 0; r < 8; ++r)
            for (int c = 0; c < 8; ++c) {
                double s = 0;
                for (int k = 0; k < 4; ++k) s += KS[r * 4 + k] * K[c * 4 + k];
                cov[r * 8 + c] -= s;
            }
    }

private:
    double wp_ = 1.0 / 20.0;   // std_weight_position
    double wv_ = 1.0 / 160.0;  // std_weight_velocity
};

// ------------------------------------------------------------------ tracks
enum class State { New, Tracked, Lost, Removed };

struct STrack {
    std::array<float, 4> tlwh_det{};  // detection box (tlwh) before the KF takes over
    std::array<float, 4> last_det{};  // last matched detection (tlwh): size source for output and association
    float score = 0;
    Vec8 mean{};
    Mat8 cov{};
    bool has_kf = false;
    State state = State::New;
    bool is_activated = false;
    int track_id = 0;
    int frame_id = 0;
    int start_frame = 0;
    int tracklet_len = 0;
    int det = -1;                     // index of the matched detection in update()'s input (last match)

    std::array<float, 4> tlwh() const {
        if (!has_kf) return tlwh_det;
        const double w = mean[2] * mean[3], h = mean[3];
        return {float(mean[0] - w / 2), float(mean[1] - h / 2), float(w), float(h)};
    }
    std::array<float, 4> xyxy() const {
        auto t = tlwh();
        return {t[0], t[1], t[0] + t[2], t[1] + t[3]};
    }
    // Kalman centre + size of the last matched detection. The KF also integrates aspect/height velocities, which
    // made boxes of briefly-missed tracks balloon (0.38 -> 0.77 of the frame width in 4 frames) and drift across
    // counting lines; position may be predicted, size never is.
    std::array<float, 4> stable_xyxy() const {
        if (!has_kf) return {tlwh_det[0], tlwh_det[1], tlwh_det[0] + tlwh_det[2], tlwh_det[1] + tlwh_det[3]};
        const float w = last_det[2], h = last_det[3];
        const float cx = float(mean[0]), cy = float(mean[1]);
        return {cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2};
    }
    std::array<float, 4> det_xyxy() const {
        return {last_det[0], last_det[1], last_det[0] + last_det[2], last_det[1] + last_det[3]};
    }
    static Vec4 to_xyah(const std::array<float, 4>& t) {
        return {t[0] + t[2] / 2.0, t[1] + t[3] / 2.0, t[2] / std::max(t[3], 1e-6f), t[3]};
    }
    int end_frame() const { return frame_id; }
};

struct Config {
    float track_high_thresh = 0.30f;
    float track_low_thresh = 0.10f;
    float new_track_thresh = 0.30f;
    float match_thresh = 0.80f;
    int track_buffer = 15;  // frames a lost track survives (max_time_lost)
    bool fuse_score = true;
    // OCR (from OC-SORT): leftover high detections vs unmatched tracks by IoU with the track's *last detection*, not
    // its Kalman prediction. Keeps the id of a person who was hidden for a while (the prediction drifts meanwhile).
    bool ocr = true;
    float ocr_iou = 0.3f;
};

// Assignment with a cost limit, equivalent to lap.lapjv(cost, extend_cost=True, cost_limit=thresh):
// the problem is extended with "unmatched" dummies costing thresh/2 each, so (i, j) is only matched
// when cost[i][j] < thresh. Solved exactly with the O(n^3) Hungarian algorithm (matrices are tiny).
inline void linear_assignment(const std::vector<float>& cost, int n, int m, float thresh,
                              std::vector<std::pair<int, int>>& matches,
                              std::vector<int>& u_a, std::vector<int>& u_b) {
    matches.clear(); u_a.clear(); u_b.clear();
    if (n == 0 || m == 0) {
        for (int i = 0; i < n; ++i) u_a.push_back(i);
        for (int j = 0; j < m; ++j) u_b.push_back(j);
        return;
    }
    const int N = n + m;
    const double INF = 1e9, half = thresh / 2.0;
    std::vector<double> a((N + 1) * (N + 1), 0.0);
    auto A = [&](int r, int c) -> double& { return a[r * (N + 1) + c]; };
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
            double v;
            if (i < n && j < m) v = cost[i * m + j];
            else if (i < n) v = (j - m == i) ? half : INF;   // row i -> its dummy column
            else if (j < m) v = (i - n == j) ? half : INF;   // dummy row -> column j
            else v = 0.0;
            A(i + 1, j + 1) = v;
        }
    std::vector<double> u(N + 1), v(N + 1);
    std::vector<int> p(N + 1), way(N + 1);
    for (int i = 1; i <= N; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<double> minv(N + 1, std::numeric_limits<double>::infinity());
        std::vector<char> used(N + 1, 0);
        do {
            used[j0] = 1;
            int i0 = p[j0], j1 = 0;
            double delta = std::numeric_limits<double>::infinity();
            for (int j = 1; j <= N; ++j)
                if (!used[j]) {
                    double cur = A(i0, j) - u[i0] - v[j];
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                    if (minv[j] < delta) { delta = minv[j]; j1 = j; }
                }
            for (int j = 0; j <= N; ++j)
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else minv[j] -= delta;
            j0 = j1;
        } while (p[j0] != 0);
        do { int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
    }
    std::vector<int> row_of_col(N + 1, -1);
    std::vector<char> row_matched(n, 0), col_matched(m, 0);
    for (int j = 1; j <= N; ++j) {
        int i = p[j] - 1, c = j - 1;
        if (i < n && c < m && cost[i * m + c] <= thresh) {
            matches.emplace_back(i, c);
            row_matched[i] = 1; col_matched[c] = 1;
        }
    }
    for (int i = 0; i < n; ++i) if (!row_matched[i]) u_a.push_back(i);
    for (int j = 0; j < m; ++j) if (!col_matched[j]) u_b.push_back(j);
}

inline float iou_xyxy(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    const float iw = std::max(0.f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float ih = std::max(0.f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float inter = iw * ih;
    const float ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    return ua > 0 ? inter / ua : 0.f;
}

class BYTETracker {
public:
    explicit BYTETracker(const Config& cfg) : cfg_(cfg) {}
    size_t n_tracks() const { return store_.size(); }  // tracked + lost (stat counters)

    // age = frames since the track started (display can require a few frames to suppress junk tracks);
    // det = index of this frame's matched detection in update()'s input (-1: none, e.g. recently_lost)
    struct Output { std::array<float, 4> xyxy; int track_id; float score; int age; int det = -1; };

    // dets: xyxy + score, already NMS-ed, in source pixels.
    std::vector<Output> update(const std::vector<std::array<float, 5>>& dets) {
        ++frame_id_;
        std::vector<STrack*> activated, refind, lost, removed;
        std::vector<STrack> det_high, det_low;
        for (size_t i = 0; i < dets.size(); ++i) {
            const auto& d = dets[i];
            STrack t;
            t.tlwh_det = {d[0], d[1], d[2] - d[0], d[3] - d[1]};
            t.score = d[4];
            t.det = int(i);
            if (d[4] >= cfg_.track_high_thresh) det_high.push_back(t);
            else if (d[4] > cfg_.track_low_thresh) det_low.push_back(t);
        }
        std::vector<STrack*> unconfirmed, tracked;
        for (auto* t : tracked_) (t->is_activated ? tracked : unconfirmed).push_back(t);
        std::vector<STrack*> pool = joint(tracked, lost_);
        for (auto* t : pool) {  // multi_predict
            if (t->state != State::Tracked) t->mean[6] = t->mean[7] = 0;  // no size drift while unmatched
            kf_.predict(t->mean, t->cov);
        }

        // 1st association: high-score detections vs tracked + lost
        std::vector<std::pair<int, int>> mt;
        std::vector<int> u_track, u_det;
        linear_assignment(dist(pool, det_high, true), (int)pool.size(), (int)det_high.size(),
                          cfg_.match_thresh, mt, u_track, u_det);
        for (auto [i, j] : mt) {
            STrack* t = pool[i];
            if (t->state == State::Tracked) { upd(*t, det_high[j]); activated.push_back(t); }
            else { reactivate(*t, det_high[j]); refind.push_back(t); }
        }

        // 2nd association: low-score detections vs remaining tracked
        std::vector<STrack*> r_tracked;
        for (int i : u_track) if (pool[i]->state == State::Tracked) r_tracked.push_back(pool[i]);
        std::vector<int> u_track2, u_det_low;
        linear_assignment(dist(r_tracked, det_low, false), (int)r_tracked.size(), (int)det_low.size(),
                          0.5f, mt, u_track2, u_det_low);
        for (auto [i, j] : mt) {
            STrack* t = r_tracked[i];
            if (t->state == State::Tracked) { upd(*t, det_low[j]); activated.push_back(t); }
            else { reactivate(*t, det_low[j]); refind.push_back(t); }
        }
        for (int i : u_track2) {
            STrack* t = r_tracked[i];
            if (t->state != State::Lost) { t->state = State::Lost; lost.push_back(t); }
        }

        // OCR: unmatched lost tracks (lost before or in this frame) vs leftover high detections, last detection IoU
        if (cfg_.ocr && !u_det.empty()) {
            std::vector<STrack*> cand;
            for (int i : u_track) if (pool[i]->state == State::Lost) cand.push_back(pool[i]);
            std::vector<STrack> dl;
            for (int j : u_det) dl.push_back(det_high[j]);
            std::vector<float> c(cand.size() * dl.size());
            for (size_t i = 0; i < cand.size(); ++i)
                for (size_t j = 0; j < dl.size(); ++j) {
                    const auto& t = dl[j].tlwh_det;
                    c[i * dl.size() + j] = 1.f - iou_xyxy(cand[i]->det_xyxy(), {t[0], t[1], t[0] + t[2], t[1] + t[3]});
                }
            std::vector<int> u_c, u_dl;
            linear_assignment(c, (int)cand.size(), (int)dl.size(), 1.f - cfg_.ocr_iou, mt, u_c, u_dl);
            std::vector<int> keep;
            for (int j : u_dl) keep.push_back(u_det[j]);
            for (auto [i, j] : mt) {
                STrack* t = cand[i];
                lost.erase(std::remove(lost.begin(), lost.end(), t), lost.end());
                reactivate(*t, dl[j]);
                refind.push_back(t);
            }
            u_det = keep;
        }

        // unconfirmed tracks vs leftover high detections
        std::vector<STrack> left;
        for (int j : u_det) left.push_back(det_high[j]);
        std::vector<int> u_unconf, u_left;
        linear_assignment(dist(unconfirmed, left, true), (int)unconfirmed.size(), (int)left.size(),
                          0.7f, mt, u_unconf, u_left);
        for (auto [i, j] : mt) { upd(*unconfirmed[i], left[j]); activated.push_back(unconfirmed[i]); }
        for (int i : u_unconf) { unconfirmed[i]->state = State::Removed; removed.push_back(unconfirmed[i]); }

        // new tracks
        for (int j : u_left) {
            if (left[j].score < cfg_.new_track_thresh) continue;
            store_.push_back(std::make_unique<STrack>(left[j]));
            STrack* t = store_.back().get();
            t->track_id = next_track_id();
            kf_.initiate(STrack::to_xyah(t->tlwh_det), t->mean, t->cov);
            t->last_det = t->tlwh_det;
            t->has_kf = true;
            t->tracklet_len = 0;
            t->state = State::Tracked;
            t->is_activated = (frame_id_ == 1);
            t->frame_id = t->start_frame = frame_id_;
            activated.push_back(t);
        }
        for (auto* t : lost_)
            if (frame_id_ - t->end_frame() > cfg_.track_buffer) { t->state = State::Removed; removed.push_back(t); }

        std::vector<STrack*> nt;
        for (auto* t : tracked_) if (t->state == State::Tracked) nt.push_back(t);
        nt = joint(nt, activated);
        nt = joint(nt, refind);
        std::vector<STrack*> nl = sub(lost_, nt);
        for (auto* t : lost) nl.push_back(t);
        nl = sub(nl, removed);
        remove_duplicates(nt, nl);
        tracked_ = nt;
        lost_ = nl;
        gc();

        std::vector<Output> out;
        for (auto* t : tracked_)
            if (t->is_activated)  // matched this frame: the detection itself (display smoothing is the caller's EMA)
                out.push_back({t->frame_id == frame_id_ ? t->det_xyxy() : t->stable_xyxy(), t->track_id, t->score,
                               frame_id_ - t->start_frame, t->frame_id == frame_id_ ? t->det : -1});
        return out;
    }

    // Recently lost tracks (missed by the detector for <= max_frames frames) at their Kalman-predicted position,
    // so a display can hold a box through short detection gaps instead of flickering.
    std::vector<Output> recently_lost(int max_frames) const {
        std::vector<Output> out;
        for (auto* t : lost_)
            if (t->is_activated && frame_id_ - t->end_frame() <= max_frames)
                out.push_back({t->stable_xyxy(), t->track_id, t->score, frame_id_ - t->start_frame});
        return out;
    }

private:
    void upd(STrack& t, const STrack& d) {
        t.frame_id = frame_id_;
        ++t.tracklet_len;
        kf_.update(t.mean, t.cov, STrack::to_xyah(d.tlwh_det));
        t.last_det = d.tlwh_det;
        t.state = State::Tracked;
        t.is_activated = true;
        t.score = d.score;
        t.det = d.det;
    }
    void reactivate(STrack& t, const STrack& d) {
        kf_.update(t.mean, t.cov, STrack::to_xyah(d.tlwh_det));
        t.last_det = d.tlwh_det;
        t.tracklet_len = 0;
        t.state = State::Tracked;
        t.is_activated = true;
        t.frame_id = frame_id_;
        t.score = d.score;
        t.det = d.det;
    }
    std::vector<float> dist(const std::vector<STrack*>& a, const std::vector<STrack>& b, bool fuse) const {
        std::vector<float> c(a.size() * b.size());
        for (size_t i = 0; i < a.size(); ++i) {
            const auto ax = a[i]->stable_xyxy();
            for (size_t j = 0; j < b.size(); ++j) {
                const auto& t = b[j].tlwh_det;
                const float iou = iou_xyxy(ax, {t[0], t[1], t[0] + t[2], t[1] + t[3]});
                c[i * b.size() + j] = (fuse && cfg_.fuse_score) ? 1.f - iou * b[j].score : 1.f - iou;
            }
        }
        return c;
    }
    static std::vector<STrack*> joint(const std::vector<STrack*>& a, const std::vector<STrack*>& b) {
        std::vector<STrack*> r = a;
        for (auto* t : b)
            if (std::none_of(r.begin(), r.end(), [&](STrack* x) { return x->track_id == t->track_id; }))
                r.push_back(t);
        return r;
    }
    static std::vector<STrack*> sub(const std::vector<STrack*>& a, const std::vector<STrack*>& b) {
        std::vector<STrack*> r;
        for (auto* t : a)
            if (std::none_of(b.begin(), b.end(), [&](STrack* x) { return x->track_id == t->track_id; }))
                r.push_back(t);
        return r;
    }
    static void remove_duplicates(std::vector<STrack*>& a, std::vector<STrack*>& b) {
        std::vector<char> da(a.size(), 0), db(b.size(), 0);
        for (size_t p = 0; p < a.size(); ++p)
            for (size_t q = 0; q < b.size(); ++q)
                if (1.f - iou_xyxy(a[p]->stable_xyxy(), b[q]->stable_xyxy()) < 0.15f) {
                    const int tp = a[p]->frame_id - a[p]->start_frame;
                    const int tq = b[q]->frame_id - b[q]->start_frame;
                    (tp > tq ? db[q] : da[p]) = 1;
                }
        std::vector<STrack*> ra, rb;
        for (size_t i = 0; i < a.size(); ++i) if (!da[i]) ra.push_back(a[i]);
        for (size_t i = 0; i < b.size(); ++i) if (!db[i]) rb.push_back(b[i]);
        a.swap(ra); b.swap(rb);
    }
    // Free tracks that are neither tracked nor lost any more.
    void gc() {
        std::vector<std::unique_ptr<STrack>> keep;
        for (auto& s : store_) {
            STrack* p = s.get();
            bool live = std::find(tracked_.begin(), tracked_.end(), p) != tracked_.end() ||
                        std::find(lost_.begin(), lost_.end(), p) != lost_.end();
            if (live) keep.push_back(std::move(s));
        }
        store_.swap(keep);
    }

    Config cfg_;
    KalmanFilterXYAH kf_;
    int frame_id_ = 0;
    std::vector<std::unique_ptr<STrack>> store_;
    std::vector<STrack*> tracked_, lost_;
};

}  // namespace bt
