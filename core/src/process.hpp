// Child processes without fork(): posix_spawn (glibc: clone(CLONE_VM|CLONE_VFORK) + exec, no allocation or
// locking in the child, exec errors reported to the caller), RAII file descriptors, PATH lookup, run-and-capture.
#pragma once

#include <sys/types.h>

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace aibox {

class UniqueFd {
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) : fd_(fd) {}
    UniqueFd(const UniqueFd&) = delete;
    UniqueFd& operator=(const UniqueFd&) = delete;
    UniqueFd(UniqueFd&& o) noexcept : fd_(o.release()) {}
    UniqueFd& operator=(UniqueFd&& o) noexcept {
        if (this != &o) reset(o.release());
        return *this;
    }
    ~UniqueFd() { reset(); }
    int get() const { return fd_; }
    bool valid() const { return fd_ >= 0; }
    int release() {
        int f = fd_;
        fd_ = -1;
        return f;
    }
    void reset(int fd = -1);

private:
    int fd_ = -1;
};

// pipe2(O_CLOEXEC): read end, write end
bool make_pipe(UniqueFd& rd, UniqueFd& wr);

// PATH lookup like execvp (a name with '/' is returned as is); "" when not found
std::string find_exe(const std::string& name, const std::string& path_env);

struct SpawnSpec {
    std::vector<std::string> argv;                   // argv[0] = resolved executable path
    const std::map<std::string, std::string>* env = nullptr;  // nullptr = inherit
    std::string cwd;                                 // "" = inherit
    int stdin_fd = -1, stdout_fd = -1, stderr_fd = -1;  // -1 = /dev/null
};

// The child starts with an empty signal mask and default SIGPIPE / SIGTERM / SIGINT / SIGHUP handling (the core
// blocks SIGTERM/SIGINT for sigwait and ignores SIGPIPE). Returns the pid, or -1 with `err` = errno.
pid_t spawn_process(const SpawnSpec& spec, int& err);

// run argv (argv[0] looked up in PATH), capture stdout; nullopt on spawn failure, timeout (killed) or non-zero exit
std::optional<std::string> run_capture(const std::vector<std::string>& argv, double timeout_s);

}  // namespace aibox
