#include "vms/pacer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "util.hpp"

namespace aibox::vms {

double JitterClock::play_at(double pts, double now) {
    const double lag = now - pts;
    if (!synced_ || pts <= last_pts_ || std::abs(lag - base_) > 1.0) {
        synced_ = true;
        base_ = lag;
        q_ = 0;
    } else {
        // base follows a lower lag at once and creeps up at 0.2 % of an excess; q keeps base + q continuous
        const double nb = lag < base_ ? lag : base_ + 0.002 * (lag - base_);
        q_ -= nb - base_;
        base_ = nb;
        q_ += lag - base_ > q_ ? 0.005 * QUANTILE : -0.005 * (1 - QUANTILE);  // the QUANTILE of the lag over base
        q_ = std::clamp(q_, 0.0, max_);
    }
    last_pts_ = pts;
    return std::clamp(pts + base_ + std::min(q_, max_), now, now + max_);
}

void BboxPacer::start() {
    std::lock_guard<std::mutex> lk(mu_);
    if (th_.joinable()) return;
    stop_ = false;
    th_ = std::thread([this] { run(); });
}

void BboxPacer::stop() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

void BboxPacer::push(const std::string& camera, double pts, std::string topic, std::string body) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        auto& q = q_[camera];
        const double due = clocks_.try_emplace(camera, max_).first->second.play_at(pts, wall_s());
        if (q.size() >= BACKLOG) {
            q.pop_front();
            superseded_++;
        }
        q.push_back({due, std::move(topic), std::move(body)});
    }
    cv_.notify_all();
}

void BboxPacer::run() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!stop_) {
        double next = -1;
        for (const auto& [cam, q] : q_)
            if (!q.empty() && (next < 0 || q.front().due < next)) next = q.front().due;
        const double now = wall_s();
        if (next < 0) {
            cv_.wait(lk);
            continue;
        }
        if (next > now) {
            cv_.wait_for(lk, std::chrono::duration<double>(next - now));
            continue;
        }
        std::vector<std::pair<std::string, std::string>> out;  // the newest due frame per camera
        for (auto& [cam, q] : q_) {
            const Item* newest = nullptr;
            size_t n = 0;
            while (n < q.size() && q[n].due <= now) newest = &q[n++];
            if (!newest) continue;
            out.emplace_back(std::move(newest->topic), std::move(newest->body));
            superseded_ += static_cast<long long>(n - 1);
            q.erase(q.begin(), q.begin() + static_cast<std::ptrdiff_t>(n));
        }
        lk.unlock();
        for (const auto& [topic, body] : out) send_(topic, body);
        lk.lock();
        sent_ += static_cast<long long>(out.size());
    }
}

}  // namespace aibox::vms
