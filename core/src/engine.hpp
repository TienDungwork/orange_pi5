// Engine child process (port of runner/aibox_runner/engine.py): spawn with the production env, restart with
// backoff, send only the difference between desired and sent models / cameras, request/response for snap / embed.
#pragma once

#include <sys/types.h>

#include <condition_variable>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "process.hpp"
#include "protocol.hpp"

namespace aibox {

// What the core needs from the engine (EngineManager, or a stub in tests / the replay tool).
class IEngine {
public:
    virtual ~IEngine() = default;
    virtual void apply(const std::map<std::string, json>& models, const std::map<std::string, json>& cameras) = 0;
    virtual std::set<std::string> camera_ids() = 0;
    virtual bool send(const json& cmd) = 0;
    // generic request/response by "req" (snap, embed); nullopt on timeout / engine down
    virtual std::optional<Message> request(const json& cmd, double timeout_s) = 0;
    // fire the snap now (as close to the event frame as possible); collect later with wait_snap()
    virtual void send_snap(const std::string& cam, const std::string& req) = 0;
    virtual std::optional<Snap> wait_snap(const std::string& req, double timeout_s) = 0;
    // a snap requested with send_snap() that will not be used: delete its file (now or when it arrives)
    virtual void discard_snap(const std::string& req) = 0;
    // a snap requested with send_snap() that is still to be collected (its file must not be swept)
    virtual bool snap_pending(const std::string&) { return false; }
    virtual std::vector<std::string> loaded() = 0;
    virtual std::map<std::string, std::string> failed() = 0;
    virtual bool running() = 0;
    virtual int restarts() = 0;
};

// environment of the engine process (LD_LIBRARY_PATH for the CIX NPU libs, malloc tuning)
std::map<std::string, std::string> engine_env(const std::map<std::string, std::string>* base = nullptr);

class EngineManager final : public IEngine {
public:
    EngineManager(std::vector<std::string> cmd, std::function<void(const Message&)> on_message, Signal& stop_event,
                  std::string cwd = "");
    ~EngineManager() override;

    void apply(const std::map<std::string, json>& models, const std::map<std::string, json>& cameras) override;
    std::set<std::string> camera_ids() override;
    bool send(const json& cmd) override;
    std::optional<Message> request(const json& cmd, double timeout_s) override;
    std::optional<Snap> snap(const std::string& cam, const std::string& req, double timeout_s = 2.0);
    void send_snap(const std::string& cam, const std::string& req) override;
    std::optional<Snap> wait_snap(const std::string& req, double timeout_s) override;
    void discard_snap(const std::string& req) override;
    bool snap_pending(const std::string& req) override;
    std::vector<std::string> loaded() override;
    std::map<std::string, std::string> failed() override;
    bool running() override;
    int restarts() override { return restarts_; }
    int stdin_stalls() const { return stdin_stalls_; }  // engine instances killed because they stopped reading
    long long stdin_dropped() const { return q_dropped_; }  // commands dropped: stdin queue full (engine not reading)
    static constexpr size_t MAX_QUEUE_BYTES = 8u << 20;
    double write_timeout_s = 5.0;                        // full stdin pipe for this long = hung engine

    static constexpr size_t MAX_LINE = 64u << 20;  // longest engine line kept (bytes)

    void start();
    void stop();
    // one stdout line (public for tests)
    void handle_line(const std::string& line);

private:
    struct Waiter {
        bool done = false;
        std::optional<Message> result;
        std::condition_variable cv;
    };

    // One line to the child's stdin, synchronously (bounded by write_timeout_s). Only the writer thread and stop()
    // call it: send() queues, so no caller - above all the stdout reader thread, which runs the rules and must keep
    // reading - ever waits on a full stdin pipe (2026-11-24 pi5 bench: the reader blocked in crop_only / snap writes
    // while the engine, stuck writing its stdout, stopped reading stdin; engine stdout writes blocked up to 9 s and
    // ~1500 frames were dropped per stall).
    bool write_line(const std::string& line);
    bool write_cmd(const json& cmd) { return write_line(dumps(cmd) + "\n"); }
    bool enqueue(const json& cmd);
    void writer_loop();
    void stop_writer();
    void sync_locked();
    bool spawn(UniqueFd& out);
    void run();
    void wake_all_waiters();
    std::shared_ptr<Waiter> add_waiter(const std::string& req);

    std::vector<std::string> cmd_;
    std::string cwd_;
    std::function<void(const Message&)> on_message_;
    Signal& stop_;

    std::mutex write_mu_;  // the child's stdin + pid
    pid_t pid_ = -1;
    UniqueFd in_fd_;  // the child's stdin
    bool exited_ = true;

    std::recursive_mutex state_mu_;
    bool running_ = false;
    std::map<std::string, json> desired_models_, desired_cams_, sent_models_, sent_cams_;
    std::vector<std::string> loaded_;
    std::map<std::string, std::string> failed_;

    std::mutex wait_mu_;
    std::map<std::string, std::shared_ptr<Waiter>> waiters_;
    std::set<std::string> discard_;

    // stdin queue (writer thread). crop_only / skip_crop of one camera + class replace their queued predecessor.
    struct OutLine {
        std::string key;  // coalescing key, "" = never replaced
        std::string line;
    };
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<OutLine> q_;
    size_t q_bytes_ = 0;
    bool q_stop_ = false;
    std::thread writer_;
    std::atomic<bool> writable_{false};      // an engine instance is up and its stdin open
    std::atomic<long long> q_dropped_{0};    // lines dropped because the queue was full
    std::atomic<long long> slow_lines_{0};   // stdout lines whose handling took > 200 ms

    std::atomic<int> restarts_{0};
    std::atomic<int> stdin_stalls_{0};
    std::thread thread_;
    std::thread stderr_thread_;
};

}  // namespace aibox
