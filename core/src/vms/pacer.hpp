// Even bbox playout for the VMS live view (the VMS app's jitter_buffer): frames reach the publisher in bursts (engine
// batches, the 20-of-25 fps sampling), so each camera's messages are sent at frame time + an adaptive delay instead
// of on arrival. When several frames of a camera are due, only the newest is sent.
#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>

namespace aibox::vms {

// play-out time of one camera's frames: base = the lowest lag seen (creeps up slowly), q = a quantile margin over it,
// the whole delay capped at max_delay; resync on a jump (> 1 s) or a non-increasing frame time
class JitterClock {
public:
    explicit JitterClock(double max_delay_s) : max_(max_delay_s) {}
    double play_at(double pts, double now);  // seconds, same clock as pts
    double delay() const { return base_ + q_; }
    // the share of frames played on time; the rest (late, ~1 in 5) is played on arrival: 0.8 keeps the playout
    // even at ~25 ms over the lowest lag (the VMS app: 0.95 + 10 ms, ~60 ms)
    static constexpr double QUANTILE = 0.8;

private:
    double max_;
    bool synced_ = false;
    double base_ = 0, q_ = 0, last_pts_ = 0;
};

class BboxPacer {
public:
    using Send = std::function<void(const std::string& topic, const std::string& body)>;
    BboxPacer(double max_delay_s, Send send) : max_(max_delay_s), send_(std::move(send)) {}
    ~BboxPacer() { stop(); }
    void start();
    void stop();
    // pts = the frame's wall-clock time (s)
    void push(const std::string& camera, double pts, std::string topic, std::string body);
    long long sent() const { return sent_; }
    long long superseded() const { return superseded_; }

private:
    struct Item {
        double due;
        std::string topic, body;
    };
    void run();

    double max_;
    Send send_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::map<std::string, std::deque<Item>> q_;
    std::map<std::string, JitterClock> clocks_;
    bool stop_ = false;
    std::thread th_;
    long long sent_ = 0, superseded_ = 0;
    static constexpr size_t BACKLOG = 16;
};

}  // namespace aibox::vms
