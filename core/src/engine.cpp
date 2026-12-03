#include "engine.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

extern char** environ;

namespace aibox {

static const char* LOGN = "aibox.engine";

std::map<std::string, std::string> engine_env(const std::map<std::string, std::string>* base) {
    std::map<std::string, std::string> env;
    if (base) {
        env = *base;
    } else {
        for (char** e = environ; e && *e; ++e) {
            const char* eq = std::strchr(*e, '=');
            if (eq) env[std::string(*e, eq - *e)] = eq + 1;
        }
    }
    // RK3588: librknnrt / librga / libav are in the system lib dirs; ONNX Runtime (runtime cpu models) in /opt
    std::string libs = "/opt/onnxruntime/lib";
    auto it = env.find("LD_LIBRARY_PATH");
    env["LD_LIBRARY_PATH"] = libs + ((it != env.end() && !it->second.empty()) ? ":" + it->second : "");
    // ffmpeg frees a ~2.7 MB RGB frame per frame; a fixed mmap threshold returns those blocks to the OS at once
    env.emplace("MALLOC_MMAP_THRESHOLD_", "131072");
    env.emplace("MALLOC_ARENA_MAX", "2");
    env.emplace("PYTHONUNBUFFERED", "1");  // fake engine
    return env;
}

static void unlink_opt(const std::optional<std::string>& p) {
    if (p) unlink_quiet(*p);
}

EngineManager::EngineManager(std::vector<std::string> cmd, std::function<void(const Message&)> on_message,
                             Signal& stop_event, std::string cwd)
    : cmd_(std::move(cmd)), cwd_(std::move(cwd)), on_message_(std::move(on_message)), stop_(stop_event) {}

EngineManager::~EngineManager() {
    if (thread_.joinable()) {
        stop_.set();
        stop();
    }
    stop_writer();
    if (stderr_thread_.joinable()) stderr_thread_.join();
}

// ------------------------------------------------------------------ desired state
void EngineManager::apply(const std::map<std::string, json>& models, const std::map<std::string, json>& cameras) {
    std::lock_guard<std::recursive_mutex> lk(state_mu_);
    desired_models_ = models;
    desired_cams_ = cameras;
    sync_locked();
}

void EngineManager::sync_locked() {
    if (!running_) return;
    for (const auto& [mid, cmd] : desired_models_) {
        auto it = sent_models_.find(mid);
        if ((it == sent_models_.end() || it->second != cmd) && send(cmd)) sent_models_[mid] = cmd;
    }
    std::vector<std::string> gone;
    for (const auto& [cid, _] : sent_cams_)
        if (!desired_cams_.count(cid)) gone.push_back(cid);
    for (const auto& cid : gone)
        if (send({{"cmd", "del"}, {"id", cid}})) sent_cams_.erase(cid);
    for (const auto& [cid, cmd] : desired_cams_) {
        auto it = sent_cams_.find(cid);
        if ((it == sent_cams_.end() || it->second != cmd) && send(cmd)) sent_cams_[cid] = cmd;
    }
    // models no longer used are not unloaded (no protocol command); they stop running without cameras
}

std::set<std::string> EngineManager::camera_ids() {
    std::lock_guard<std::recursive_mutex> lk(state_mu_);
    std::set<std::string> out;
    for (const auto& [cid, _] : desired_cams_) out.insert(cid);
    return out;
}

std::vector<std::string> EngineManager::loaded() {
    std::lock_guard<std::recursive_mutex> lk(state_mu_);
    return loaded_;
}

std::map<std::string, std::string> EngineManager::failed() {
    std::lock_guard<std::recursive_mutex> lk(state_mu_);
    return failed_;
}

bool EngineManager::running() {
    std::lock_guard<std::recursive_mutex> lk(state_mu_);
    return running_;
}

// ------------------------------------------------------------------ request / response
std::shared_ptr<EngineManager::Waiter> EngineManager::add_waiter(const std::string& req) {
    auto w = std::make_shared<Waiter>();
    std::lock_guard<std::mutex> lk(wait_mu_);
    waiters_[req] = w;
    return w;
}

std::optional<Message> EngineManager::request(const json& cmd, double timeout_s) {
    std::string req = py_str(get_or_null(cmd, "req"));
    auto w = add_waiter(req);
    std::optional<Message> out;
    if (send(cmd)) {
        std::unique_lock<std::mutex> lk(wait_mu_);
        w->cv.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return w->done; });
        out = w->result;
    }
    std::lock_guard<std::mutex> lk(wait_mu_);
    auto it = waiters_.find(req);
    if (it != waiters_.end() && it->second == w) waiters_.erase(it);
    return out;
}

std::optional<Snap> EngineManager::snap(const std::string& cam, const std::string& req, double timeout_s) {
    auto m = request({{"cmd", "snap"}, {"id", cam}, {"req", req}}, timeout_s);
    if (m && std::holds_alternative<Snap>(*m)) return std::get<Snap>(*m);
    return std::nullopt;
}

void EngineManager::send_snap(const std::string& cam, const std::string& req) {
    auto w = add_waiter(req);
    if (!send({{"cmd", "snap"}, {"id", cam}, {"req", req}})) {
        std::lock_guard<std::mutex> lk(wait_mu_);
        w->done = true;
        w->cv.notify_all();
    }
}

std::optional<Snap> EngineManager::wait_snap(const std::string& req, double timeout_s) {
    std::unique_lock<std::mutex> lk(wait_mu_);
    auto it = waiters_.find(req);
    if (it == waiters_.end()) return std::nullopt;
    auto w = it->second;
    w->cv.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return w->done; });
    waiters_.erase(req);
    if (const Snap* s = w->result.has_value() ? std::get_if<Snap>(&w->result.value()) : nullptr) return *s;
    return std::nullopt;
}

void EngineManager::discard_snap(const std::string& req) {
    std::lock_guard<std::mutex> lk(wait_mu_);
    auto it = waiters_.find(req);
    if (it == waiters_.end()) return;
    if (it->second->result.has_value()) {
        if (const Snap* s = std::get_if<Snap>(&it->second->result.value())) unlink_opt(s->path);
        waiters_.erase(it);
    } else {
        discard_.insert(req);
    }
}

bool EngineManager::snap_pending(const std::string& req) {
    std::lock_guard<std::mutex> lk(wait_mu_);
    return waiters_.count(req) > 0 && !discard_.count(req);
}

void EngineManager::wake_all_waiters() {
    std::lock_guard<std::mutex> lk(wait_mu_);
    for (auto& [_, w] : waiters_) {
        w->done = true;
        w->cv.notify_all();
    }
}

// ------------------------------------------------------------------ lifecycle
void EngineManager::start() {
    writer_ = std::thread([this] { writer_loop(); });
    thread_ = std::thread([this] { run(); });
}

void EngineManager::stop_writer() {
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        q_stop_ = true;
    }
    q_cv_.notify_all();
    if (writer_.joinable()) writer_.join();
}

void EngineManager::writer_loop() {
    for (;;) {
        OutLine o;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            q_cv_.wait(lk, [&] { return q_stop_ || !q_.empty(); });
            if (q_stop_) return;
            o = std::move(q_.front());
            q_.pop_front();
            q_bytes_ -= o.line.size();
        }
        write_line(o.line);  // a dead / killed instance: the line is lost, the restart replays the desired state
    }
}

bool EngineManager::enqueue(const json& cmd) {
    std::string line = dumps(cmd) + "\n";
    std::string key;
    const std::string c = py_str(get_or_null(cmd, "cmd"));
    if (c == "crop_only" || c == "skip_crop")  // only the newest list of a camera + class matters
        key = c + "|" + py_str(get_or_null(cmd, "id")) + "|" + py_str(get_or_null(cmd, "cls"));
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (q_stop_) return false;
        if (!key.empty())
            for (auto it = q_.rbegin(); it != q_.rend(); ++it)
                if (it->key == key) {
                    q_bytes_ = q_bytes_ - it->line.size() + line.size();
                    it->line = std::move(line);
                    return true;
                }
        if (q_bytes_ + line.size() > MAX_QUEUE_BYTES) {
            long long n = ++q_dropped_;
            if (n <= 10 || n % 1000 == 0)
                LOGW(LOGN, "engine stdin queue full (%zu bytes): command %s dropped (%lld so far)", q_bytes_, c.c_str(), n);
            return false;
        }
        q_bytes_ += line.size();
        q_.push_back({std::move(key), std::move(line)});
    }
    q_cv_.notify_one();
    return true;
}

void EngineManager::stop() {
    stop_writer();  // queued commands are moot; "quit" goes out directly
    write_cmd({{"cmd", "quit"}});
    auto wait_exit = [&](double secs) {
        double end = mono_s() + secs;
        while (mono_s() < end) {
            {
                std::lock_guard<std::mutex> lk(write_mu_);
                if (exited_) return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return false;
    };
    if (!wait_exit(10.0)) {
        {
            std::lock_guard<std::mutex> lk(write_mu_);
            if (pid_ > 0) kill(pid_, SIGTERM);
        }
        if (!wait_exit(5.0)) {
            std::lock_guard<std::mutex> lk(write_mu_);
            if (pid_ > 0) kill(pid_, SIGKILL);
        }
    }
    if (thread_.joinable()) thread_.join();
    if (stderr_thread_.joinable()) stderr_thread_.join();
}

// queued for the writer thread: never blocks the caller (false: no engine instance up / the queue is full)
bool EngineManager::send(const json& cmd) {
    if (!writable_) return false;
    return enqueue(cmd);
}

bool EngineManager::write_line(const std::string& line) {
    std::lock_guard<std::mutex> lk(write_mu_);
    if (pid_ <= 0 || exited_ || !in_fd_.valid()) return false;
    // the child's stdin is non-blocking: an engine that stops reading cannot block the core (the engine reader, the
    // config thread and the event encoder all send). After write_timeout_s with a full pipe the engine is
    // considered hung and killed; the run loop restarts it and replays the desired state.
    double deadline = mono_s() + write_timeout_s;
    size_t off = 0;
    while (off < line.size()) {
        ssize_t n = ::write(in_fd_.get(), line.data() + off, line.size() - off);
        if (n >= 0) {
            off += static_cast<size_t>(n);
            continue;
        }
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;  // EPIPE: the engine is gone
        double left = deadline - mono_s();
        if (left > 0) {
            struct pollfd pfd {in_fd_.get(), POLLOUT, 0};
            int r = poll(&pfd, 1, static_cast<int>(left * 1000) + 1);
            if (r > 0 || (r < 0 && errno == EINTR)) continue;
        }
        stdin_stalls_++;
        LOGE(LOGN, "engine stopped reading its stdin (pipe full for %.1f s): killing it, it is restarted", write_timeout_s);
        if (pid_ > 0) kill(pid_, SIGKILL);
        in_fd_.reset();  // nothing more is written to this instance
        writable_ = false;
        return false;
    }
    return true;
}

// Engine stderr -> log lines (the fd is owned by the thread).
static void pump_stderr(UniqueFd fd) {
    std::string buf;
    char chunk[4096];
    for (;;) {
        ssize_t r = read(fd.get(), chunk, sizeof chunk);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) break;
        buf.append(chunk, static_cast<size_t>(r));
        size_t pos;
        while ((pos = buf.find('\n')) != std::string::npos) {
            std::string line = buf.substr(0, pos);
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            LOGI(LOGN, "engine: %s", line.c_str());
            buf.erase(0, pos + 1);
        }
        if (buf.size() > EngineManager::MAX_LINE) buf.clear();  // a line without end: drop it
    }
    if (!buf.empty()) LOGI(LOGN, "engine: %s", buf.c_str());
}

bool EngineManager::spawn(UniqueFd& out) {
    {
        std::string joined;
        for (const auto& a : cmd_) joined += (joined.empty() ? "" : " ") + a;
        LOGI(LOGN, "starting engine: %s", joined.c_str());
    }
    if (cmd_.empty()) return false;
    auto env = engine_env();
    auto pit = env.find("PATH");
    SpawnSpec spec;
    spec.argv = cmd_;
    spec.argv[0] = find_exe(cmd_[0], pit == env.end() ? "" : pit->second);
    if (spec.argv[0].empty()) spec.argv[0] = cmd_[0];
    spec.env = &env;
    spec.cwd = cwd_;
    UniqueFd in_r, in_w, out_r, out_w, err_r, err_w;
    if (!make_pipe(in_r, in_w) || !make_pipe(out_r, out_w) || !make_pipe(err_r, err_w)) {
        LOGE(LOGN, "cannot start engine: pipe: %s", std::strerror(errno));
        return false;
    }
    spec.stdin_fd = in_r.get();
    spec.stdout_fd = out_w.get();
    spec.stderr_fd = err_w.get();
    if (stderr_thread_.joinable()) stderr_thread_.join();
    {
        std::lock_guard<std::mutex> wlk(write_mu_);
        int err = 0;
        pid_t pid = spawn_process(spec, err);
        if (pid < 0) {  // Popen raises OSError
            LOGE(LOGN, "cannot start engine %s: %s", cmd_[0].c_str(), std::strerror(err));
            return false;
        }
        pid_ = pid;
        in_fd_ = std::move(in_w);
        int fl = fcntl(in_fd_.get(), F_GETFL);
        if (fl >= 0) fcntl(in_fd_.get(), F_SETFL, fl | O_NONBLOCK);
        exited_ = false;
        {  // commands queued for the previous instance are moot: the desired state is replayed below
            std::lock_guard<std::mutex> qlk(q_mu_);
            q_.clear();
            q_bytes_ = 0;
        }
        writable_ = true;
    }
    // the child's ends close here (if the parent kept them, EOF would never come)
    in_r.reset();
    out_w.reset();
    err_w.reset();
    out = std::move(out_r);
    stderr_thread_ = std::thread(pump_stderr, std::move(err_r));

    std::lock_guard<std::recursive_mutex> lk(state_mu_);
    sent_models_.clear();
    sent_cams_.clear();
    loaded_.clear();
    failed_.clear();
    running_ = true;
    sync_locked();
    return true;
}

void EngineManager::run() {
    double backoff = 1.0;
    while (!stop_.is_set()) {
        double started = mono_s();
        std::string code = "None";
        UniqueFd out;
        if (spawn(out)) {
            std::string buf;
            std::vector<char> chunk(65536);
            for (;;) {
                ssize_t r = read(out.get(), chunk.data(), chunk.size());
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) break;
                buf.append(chunk.data(), static_cast<size_t>(r));
                size_t start = 0, pos;
                while ((pos = buf.find('\n', start)) != std::string::npos) {
                    std::string line = buf.substr(start, pos - start + 1);
                    start = pos + 1;
                    const double t0 = mono_s();
                    try {
                        handle_line(line);
                    } catch (const std::exception& e) {
                        LOGE(LOGN, "bad engine line: %.200s (%s)", line.c_str(), e.what());
                    }
                    // the engine waits on this thread (its stdout pipe): a slow line stalls its frames
                    const double took = mono_s() - t0;
                    if (took > 0.2) {
                        long long n = ++slow_lines_;
                        if (n <= 20 || n % 100 == 0)
                            LOGW(LOGN, "engine line handled in %.0f ms (%lld slow so far): %.80s", took * 1000, n,
                                 line.c_str());
                    }
                }
                buf.erase(0, start);
                if (buf.size() > MAX_LINE) {
                    LOGE(LOGN, "engine line longer than %zu bytes dropped", MAX_LINE);
                    buf.clear();
                }
            }
            if (!buf.empty()) {
                try {
                    handle_line(buf);
                } catch (const std::exception& e) {
                    LOGE(LOGN, "bad engine line: %.200s (%s)", buf.c_str(), e.what());
                }
            }
            out.reset();
            pid_t pid;
            {
                std::lock_guard<std::mutex> lk(write_mu_);
                pid = pid_;
            }
            int st = 0;
            while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
            }
            code = WIFEXITED(st) ? std::to_string(WEXITSTATUS(st)) : std::to_string(-WTERMSIG(st));
            std::lock_guard<std::mutex> lk(write_mu_);
            in_fd_.reset();
            pid_ = -1;
            exited_ = true;
            writable_ = false;
        }
        {
            std::lock_guard<std::recursive_mutex> lk(state_mu_);
            running_ = false;
        }
        wake_all_waiters();
        if (stop_.is_set()) break;
        restarts_++;
        backoff = (mono_s() - started > 60) ? 1.0 : std::min(30.0, backoff * 2);
        LOGE(LOGN, "engine exited with code %s; restarting in %.0fs", code.c_str(), backoff);
        stop_.wait(backoff);
    }
}

void EngineManager::handle_line(const std::string& line) {
    auto msg = parse_line(line);
    if (!msg) {
        std::string s = strip(line);
        if (!s.empty()) LOGD(LOGN, "engine (non-protocol): %.300s", s.c_str());
        return;
    }
    if (auto* s = std::get_if<Snap>(&*msg)) {
        std::lock_guard<std::mutex> lk(wait_mu_);
        if (discard_.count(s->req)) {
            discard_.erase(s->req);
            waiters_.erase(s->req);
            unlink_opt(s->path);
            return;
        }
        auto it = waiters_.find(s->req);
        if (it != waiters_.end()) {
            it->second->result = *msg;
            it->second->done = true;
            it->second->cv.notify_all();
        } else {
            // nobody waits (timed out / restarted): the Python runner left these files in the snap dir
            unlink_opt(s->path);
        }
        return;
    }
    if (auto* e = std::get_if<EmbedResult>(&*msg)) {
        std::lock_guard<std::mutex> lk(wait_mu_);
        auto it = waiters_.find(e->req);
        if (it != waiters_.end()) {
            it->second->result = *msg;
            it->second->done = true;
            it->second->cv.notify_all();
        }
        return;
    }
    if (auto* m = std::get_if<ModelsMsg>(&*msg)) {
        {
            std::lock_guard<std::recursive_mutex> lk(state_mu_);
            loaded_ = m->loaded;
            failed_ = m->failed;
        }
        for (const auto& [mid, err] : m->failed) LOGE(LOGN, "engine failed to load model %s: %s", mid.c_str(), err.c_str());
    } else if (auto* l = std::get_if<Log>(&*msg)) {
        std::string lv;
        for (char c : l->level) lv += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        LogLevel level = lv == "error" ? LogLevel::Error
                         : (lv == "warn" || lv == "warning") ? LogLevel::Warning
                         : lv == "debug" ? LogLevel::Debug
                                         : LogLevel::Info;
        logf(level, LOGN, "engine: %s", l->msg.c_str());
        return;
    }
    on_message_(*msg);
}

}  // namespace aibox
