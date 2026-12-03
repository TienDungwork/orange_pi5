// OC-SORT (Cao et al., "Observation-Centric SORT", CVPR 2023), ported from noahcao/OC_SORT trackers/ocsort_tracker
// (ocsort.py, association.py, kalmanfilter.py with freeze/unfreeze). Same interface as bt::BYTETracker so the engine
// can switch trackers (--tracker ocsort). No external dependencies.
//
//   OCM  association cost adds the consistency between a track's motion direction (observation delta_t frames ago ->
//        last observation) and the direction to each detection
//   ORU  after a track is re-associated following a gap, its Kalman filter is rolled back to the last observation and
//        re-updated along a linearly interpolated virtual trajectory (no error accumulated while occluded)
//   OCR  a last chance for unmatched tracks: IoU of their *last observation* (not the prediction) with leftovers
//   BYTE low-score detections are matched to unmatched tracks in a second round
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <vector>

#include "bytetrack.hpp"  // linear_assignment, iou_xyxy, Config

namespace oc {

using Box = std::array<float, 4>;  // xyxy

struct Params {
    float det_thresh = 0.30f;   // high-score detections (1st round); lower ones go to the BYTE round
    float low_thresh = 0.10f;   // detections below are dropped
    float new_thresh = 0.50f;   // a new track needs at least this score
    float iou_thresh = 0.30f;
    int max_age = 30;           // frames a lost track survives
    int delta_t = 3;            // observation lag for the motion direction (OCM)
    float inertia = 0.2f;       // weight of the direction consistency cost
};

// ------------------------------------------------------------------ Kalman filter (u, v, s, r, du, dv, ds)
// filterpy-style KF as in OC_SORT/kalmanfilter.py, dim_x 7, dim_z 4, constant velocity on u, v, s.
struct KF {
    double x[7]{}, P[49]{};
    double Q[49]{}, R[16]{};

    void init(const double z[4]) {
        std::fill(std::begin(x), std::end(x), 0.0);
        for (int i = 0; i < 4; ++i) x[i] = z[i];
        std::fill(std::begin(P), std::end(P), 0.0);
        std::fill(std::begin(Q), std::end(Q), 0.0);
        std::fill(std::begin(R), std::end(R), 0.0);
        for (int i = 0; i < 7; ++i) P[i * 7 + i] = (i >= 4 ? 1000.0 : 1.0) * 10.0;  // P[4:,4:] *= 1000; P *= 10
        for (int i = 0; i < 7; ++i) Q[i * 7 + i] = (i >= 4 ? 0.01 : 1.0);            // Q[4:,4:] *= 0.01
        Q[6 * 7 + 6] *= 0.01;                                                       // Q[-1,-1] *= 0.01
        for (int i = 0; i < 4; ++i) R[i * 4 + i] = (i >= 2 ? 10.0 : 1.0);            // R[2:,2:] *= 10
    }

    void predict() {
        // F: u += du, v += dv, s += ds
        double nx[7];
        for (int i = 0; i < 7; ++i) nx[i] = x[i];
        nx[0] += x[4];
        nx[1] += x[5];
        nx[2] += x[6];
        std::copy(nx, nx + 7, x);
        // P = F P F^T + Q
        auto F = [](int r, int c) { return double(r == c) + ((r < 3 && c == r + 4) ? 1.0 : 0.0); };
        double FP[49], N[49];
        for (int r = 0; r < 7; ++r)
            for (int c = 0; c < 7; ++c) {
                double s = 0;
                for (int k = 0; k < 7; ++k) s += F(r, k) * P[k * 7 + c];
                FP[r * 7 + c] = s;
            }
        for (int r = 0; r < 7; ++r)
            for (int c = 0; c < 7; ++c) {
                double s = 0;
                for (int k = 0; k < 7; ++k) s += FP[r * 7 + k] * F(c, k);
                N[r * 7 + c] = s + Q[r * 7 + c];
            }
        std::copy(N, N + 49, P);
    }

    void update(const double z[4]) {
        // H = [I4 0]; S = P[:4,:4] + R; K = P[:, :4] S^-1
        double S[16];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) S[r * 4 + c] = P[r * 7 + c] + R[r * 4 + c];
        double Si[16];
        if (!inv4(S, Si)) return;
        double K[28];
        for (int r = 0; r < 7; ++r)
            for (int c = 0; c < 4; ++c) {
                double s = 0;
                for (int k = 0; k < 4; ++k) s += P[r * 7 + k] * Si[k * 4 + c];
                K[r * 4 + c] = s;
            }
        double y[4];
        for (int i = 0; i < 4; ++i) y[i] = z[i] - x[i];
        for (int r = 0; r < 7; ++r)
            for (int k = 0; k < 4; ++k) x[r] += K[r * 4 + k] * y[k];
        // P = (I - K H) P
        double N[49];
        for (int r = 0; r < 7; ++r)
            for (int c = 0; c < 7; ++c) {
                double s = P[r * 7 + c];
                for (int k = 0; k < 4; ++k) s -= K[r * 4 + k] * P[k * 7 + c];
                N[r * 7 + c] = s;
            }
        std::copy(N, N + 49, P);
    }

    static bool inv4(const double m[16], double out[16]) {
        double a[4][8];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 8; ++c) a[r][c] = c < 4 ? m[r * 4 + c] : double(c - 4 == r);
        for (int c = 0; c < 4; ++c) {
            int p = c;
            for (int r = c + 1; r < 4; ++r) if (std::abs(a[r][c]) > std::abs(a[p][c])) p = r;
            if (std::abs(a[p][c]) < 1e-12) return false;
            std::swap(a[p], a[c]);
            const double d = a[c][c];
            for (int k = 0; k < 8; ++k) a[c][k] /= d;
            for (int r = 0; r < 4; ++r)
                if (r != c) {
                    const double f = a[r][c];
                    for (int k = 0; k < 8; ++k) a[r][k] -= f * a[c][k];
                }
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) out[r * 4 + c] = a[r][c + 4];
        return true;
    }
};

inline void to_z(const Box& b, double z[4]) {
    const double w = b[2] - b[0], h = b[3] - b[1];
    z[0] = b[0] + w / 2.0;
    z[1] = b[1] + h / 2.0;
    z[2] = w * h;
    z[3] = w / std::max(h, 1e-6);
}

inline Box from_x(const double x[7]) {
    const double s = std::max(x[2], 1e-6), w = std::sqrt(s * std::max(x[3], 1e-6)), h = s / std::max(w, 1e-6);
    return {float(x[0] - w / 2), float(x[1] - h / 2), float(x[0] + w / 2), float(x[1] + h / 2)};
}

inline std::array<double, 2> direction(const Box& a, const Box& b) {  // unit vector centre(a) -> centre(b)
    const double dx = (b[0] + b[2]) / 2.0 - (a[0] + a[2]) / 2.0, dy = (b[1] + b[3]) / 2.0 - (a[1] + a[3]) / 2.0;
    const double n = std::sqrt(dx * dx + dy * dy) + 1e-6;
    return {dy / n, dx / n};  // (y, x) like speed_direction()
}

// ------------------------------------------------------------------ track
struct Track {
    KF kf;
    int id = 0;
    int age = 0;                 // frames since creation
    int hits = 0, hit_streak = 0;
    int det = -1;                // index of the last matched detection in update()'s input
    int time_since_update = 0;
    float score = 0;
    bool has_obs = false;
    Box last_obs{};
    std::map<int, Box> obs;      // age -> observation (only the last delta_t+1 are needed)
    std::array<double, 2> velocity{0, 0};
    bool has_velocity = false;
    // ORU: KF snapshot at the last observation, taken when the track is first missed
    bool frozen = false;
    KF saved;
    int saved_age = 0;

    void init(const Box& b, float s, int track_id, int delta_t) {
        double z[4];
        to_z(b, z);
        kf.init(z);
        id = track_id;
        score = s;
        last_obs = b;
        has_obs = true;
        obs[0] = b;
        (void)delta_t;
    }

    Box predict() {
        if (kf.x[6] + kf.x[2] <= 0) kf.x[6] = 0;
        kf.predict();
        ++age;
        if (time_since_update > 0) hit_streak = 0;
        ++time_since_update;
        return from_x(kf.x);
    }

    // observation delta_t frames back (or the closest older one), for the motion direction
    Box k_previous(int delta_t) const {
        for (int k = delta_t; k >= 1; --k) {
            auto it = obs.find(age - k);
            if (it != obs.end()) return it->second;
        }
        return last_obs;
    }

    void update(const Box& b, float s, int delta_t) {
        if (has_obs) {
            Box prev = last_obs;
            for (int k = delta_t; k >= 1; --k) {
                auto it = obs.find(age - k);
                if (it != obs.end()) { prev = it->second; break; }
            }
            velocity = direction(prev, b);
            has_velocity = true;
        }
        double z[4];
        to_z(b, z);
        if (frozen) {  // ORU: replay the gap along a virtual linear trajectory from the last observation
            const int gap = age - saved_age;
            kf = saved;
            const Box a = last_obs;
            for (int i = 1; i <= gap; ++i) {
                const float f = float(i) / float(gap);
                Box v;
                for (int q = 0; q < 4; ++q) v[q] = a[q] + (b[q] - a[q]) * f;
                double vz[4];
                to_z(v, vz);
                if (kf.x[6] + kf.x[2] <= 0) kf.x[6] = 0;
                kf.predict();
                if (i < gap) kf.update(vz);
            }
            frozen = false;
        }
        kf.update(z);
        last_obs = b;
        has_obs = true;
        obs[age] = b;
        while (!obs.empty() && obs.begin()->first < age - delta_t - 1) obs.erase(obs.begin());
        time_since_update = 0;
        ++hits;
        ++hit_streak;
        score = s;
    }

    // update(None): from now on a re-association replays the gap from the snapshot taken after the last update
    void miss() { frozen = true; }
};

class OCSort {
public:
    explicit OCSort(const Params& p = Params()) : p_(p) {}

    using Output = bt::BYTETracker::Output;

    std::vector<Output> update(const std::vector<std::array<float, 5>>& dets) {
        ++frame_;
        // predict
        std::vector<Box> trk_boxes;
        trk_boxes.reserve(tracks_.size());
        for (auto& t : tracks_) {
            if (t->time_since_update == 0) {  // last frame had an observation: snapshot for a possible ORU later
                t->saved = t->kf;
                t->saved_age = t->age;
            }
            trk_boxes.push_back(t->predict());
        }

        std::vector<int> hi, lo;
        for (int i = 0; i < int(dets.size()); ++i) {
            if (dets[i][4] >= p_.det_thresh) hi.push_back(i);
            else if (dets[i][4] > p_.low_thresh) lo.push_back(i);
        }
        auto box_of = [&](int i) { return Box{dets[i][0], dets[i][1], dets[i][2], dets[i][3]}; };

        // 1st round: IoU + OCM direction consistency, high-score detections
        const int nt = int(tracks_.size()), nh = int(hi.size());
        std::vector<char> t_done(nt, 0), d_done(dets.size(), 0);
        {
            std::vector<float> cost(size_t(nh) * nt);
            std::vector<float> iou(size_t(nh) * nt);
            for (int a = 0; a < nh; ++a) {
                const Box d = box_of(hi[a]);
                for (int b = 0; b < nt; ++b) {
                    const float io = bt::iou_xyxy(d, trk_boxes[b]);
                    float angle = 0;
                    const Track& t = *tracks_[b];
                    if (t.has_velocity) {
                        const auto dir = direction(t.k_previous(p_.delta_t), d);
                        double cosv = std::clamp(t.velocity[0] * dir[0] + t.velocity[1] * dir[1], -1.0, 1.0);
                        const double diff = (M_PI / 2.0 - std::abs(std::acos(cosv))) / M_PI;
                        angle = float(diff * p_.inertia * dets[hi[a]][4]);
                    }
                    iou[size_t(a) * nt + b] = io;
                    cost[size_t(a) * nt + b] = -(io + angle);
                }
            }
            match(cost, iou, nh, nt, [&](int a, int b) {
                tracks_[b]->update(box_of(hi[a]), dets[hi[a]][4], p_.delta_t);
                tracks_[b]->det = hi[a];
                d_done[hi[a]] = t_done[b] = 1;
            });
        }
        // BYTE: low-score detections vs unmatched tracks (IoU with the prediction)
        assoc_iou(lo, d_done, t_done, dets, [&](int b) { return trk_boxes[b]; });
        // OCR: leftover high detections vs unmatched tracks' last observations
        assoc_iou(hi, d_done, t_done, dets, [&](int b) { return tracks_[b]->last_obs; });

        for (int b = 0; b < nt; ++b) if (!t_done[b]) tracks_[b]->miss();
        for (int i : hi) {
            if (d_done[i] || dets[i][4] < p_.new_thresh) continue;
            auto t = std::make_unique<Track>();
            t->init(box_of(i), dets[i][4], bt::next_track_id(), p_.delta_t);
            t->hits = t->hit_streak = 1;
            t->det = i;
            tracks_.push_back(std::move(t));
        }
        // output tracks observed this frame (OC-SORT outputs the observation itself)
        std::vector<Output> out;
        for (auto& t : tracks_)
            if (t->time_since_update < 1) out.push_back({t->last_obs, t->id, t->score, t->age, t->det});
        tracks_.erase(std::remove_if(tracks_.begin(), tracks_.end(),
                                     [&](const std::unique_ptr<Track>& t) { return t->time_since_update > p_.max_age; }),
                      tracks_.end());
        return out;
    }

    // tracks missed for 1..max_frames frames: Kalman centre, size of the last observation (like BYTETracker)
    std::vector<Output> recently_lost(int max_frames) const {
        std::vector<Output> out;
        for (auto& t : tracks_)
            if (t->time_since_update >= 1 && t->time_since_update <= max_frames && t->hits >= 3) {
                const Box k = from_x(t->kf.x);
                const float cx = (k[0] + k[2]) / 2, cy = (k[1] + k[3]) / 2;
                const float w = t->last_obs[2] - t->last_obs[0], h = t->last_obs[3] - t->last_obs[1];
                out.push_back({{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2}, t->id, t->score, t->age});
            }
        return out;
    }

private:
    template <class F>
    void match(const std::vector<float>& cost, const std::vector<float>& iou, int n, int m, F on_match) {
        if (n == 0 || m == 0) return;
        // OC_SORT: if every row/column has at most one IoU > thresh, take those directly; else Hungarian on -(iou+angle)
        std::vector<std::pair<int, int>> mt;
        std::vector<int> ua, ub;
        // shift costs to be >= 0 for the limited assignment: cost' = cost + 2 (cost in [-1.2, 0.1])
        std::vector<float> c2(cost.size());
        for (size_t i = 0; i < cost.size(); ++i) c2[i] = cost[i] + 2.f;
        bt::linear_assignment(c2, n, m, 2.f, mt, ua, ub);
        for (auto [a, b] : mt)
            if (iou[size_t(a) * m + b] >= p_.iou_thresh) on_match(a, b);
    }

    template <class G>
    void assoc_iou(const std::vector<int>& idx, std::vector<char>& d_done, std::vector<char>& t_done,
                   const std::vector<std::array<float, 5>>& dets, G box_of_track) {
        std::vector<int> ds, ts;
        for (int i : idx) if (!d_done[i]) ds.push_back(i);
        for (int b = 0; b < int(tracks_.size()); ++b) if (!t_done[b]) ts.push_back(b);
        if (ds.empty() || ts.empty()) return;
        std::vector<float> cost(ds.size() * ts.size()), iou(cost.size());
        for (size_t a = 0; a < ds.size(); ++a)
            for (size_t b = 0; b < ts.size(); ++b) {
                const Box d{dets[ds[a]][0], dets[ds[a]][1], dets[ds[a]][2], dets[ds[a]][3]};
                const float io = bt::iou_xyxy(d, box_of_track(ts[b]));
                iou[a * ts.size() + b] = io;
                cost[a * ts.size() + b] = -io;
            }
        match(cost, iou, int(ds.size()), int(ts.size()), [&](int a, int b) {
            const int i = ds[a], t = ts[b];
            tracks_[t]->update(Box{dets[i][0], dets[i][1], dets[i][2], dets[i][3]}, dets[i][4], p_.delta_t);
            tracks_[t]->det = i;
            d_done[i] = t_done[t] = 1;
        });
    }

    Params p_;
    std::vector<std::unique_ptr<Track>> tracks_;
    int frame_ = 0;
};

}  // namespace oc
