#include "process.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <memory>

#include "util.hpp"

extern char** environ;

namespace aibox {

void UniqueFd::reset(int fd) {
    if (fd_ >= 0) ::close(fd_);
    fd_ = fd;
}

bool make_pipe(UniqueFd& rd, UniqueFd& wr) {
    int p[2];
    if (pipe2(p, O_CLOEXEC) != 0) return false;
    rd.reset(p[0]);
    wr.reset(p[1]);
    return true;
}

std::string find_exe(const std::string& name, const std::string& path_env) {
    if (name.empty()) return "";
    if (name.find('/') != std::string::npos) return name;
    std::string path = path_env.empty() ? "/usr/local/bin:/usr/bin:/bin" : path_env;
    size_t i = 0;
    while (i <= path.size()) {
        size_t j = path.find(':', i);
        if (j == std::string::npos) j = path.size();
        std::string cand = (j > i ? path.substr(i, j - i) : std::string(".")) + "/" + name;
        if (access(cand.c_str(), X_OK) == 0) return cand;
        i = j + 1;
    }
    return "";
}

namespace {
struct FileActions {
    posix_spawn_file_actions_t fa;
    bool ok;
    FileActions() : ok(posix_spawn_file_actions_init(&fa) == 0) {}
    ~FileActions() {
        if (ok) posix_spawn_file_actions_destroy(&fa);
    }
    FileActions(const FileActions&) = delete;
    FileActions& operator=(const FileActions&) = delete;
};
struct SpawnAttr {
    posix_spawnattr_t at;
    bool ok;
    SpawnAttr() : ok(posix_spawnattr_init(&at) == 0) {}
    ~SpawnAttr() {
        if (ok) posix_spawnattr_destroy(&at);
    }
    SpawnAttr(const SpawnAttr&) = delete;
    SpawnAttr& operator=(const SpawnAttr&) = delete;
};
}  // namespace

pid_t spawn_process(const SpawnSpec& spec, int& err) {
    err = 0;
    if (spec.argv.empty()) {
        err = ENOENT;
        return -1;
    }
    // every buffer the child sees is built before the spawn and outlives it
    std::vector<std::string> args = spec.argv;
    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    std::vector<std::string> env_s;
    std::vector<char*> envp;
    char** envpp = environ;
    if (spec.env) {
        env_s.reserve(spec.env->size());
        for (const auto& [k, v] : *spec.env) env_s.push_back(k + "=" + v);
        envp.reserve(env_s.size() + 1);
        for (auto& s : env_s) envp.push_back(s.data());
        envp.push_back(nullptr);
        envpp = envp.data();
    }
    FileActions fa;
    SpawnAttr at;
    if (!fa.ok || !at.ok) {
        err = ENOMEM;
        return -1;
    }
    auto redirect = [&](int fd, int target, int flags) {
        return fd >= 0 ? posix_spawn_file_actions_adddup2(&fa.fa, fd, target)
                       : posix_spawn_file_actions_addopen(&fa.fa, target, "/dev/null", flags, 0);
    };
    int rc = redirect(spec.stdin_fd, 0, O_RDONLY);
    if (!rc) rc = redirect(spec.stdout_fd, 1, O_WRONLY);
    if (!rc) rc = redirect(spec.stderr_fd, 2, O_WRONLY);
    if (!rc && !spec.cwd.empty()) rc = posix_spawn_file_actions_addchdir_np(&fa.fa, spec.cwd.c_str());
    sigset_t none, defs;
    sigemptyset(&none);
    sigemptyset(&defs);
    for (int s : {SIGPIPE, SIGTERM, SIGINT, SIGHUP}) sigaddset(&defs, s);
    if (!rc) rc = posix_spawnattr_setsigmask(&at.at, &none);
    if (!rc) rc = posix_spawnattr_setsigdefault(&at.at, &defs);
    if (!rc) rc = posix_spawnattr_setflags(&at.at, POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF);
    if (rc) {
        err = rc;
        return -1;
    }
    pid_t pid = -1;
    rc = posix_spawn(&pid, argv[0], &fa.fa, &at.at, argv.data(), envpp);
    if (rc != 0) {
        err = rc;
        return -1;
    }
    return pid;
}

std::optional<std::string> run_capture(const std::vector<std::string>& argv_in, double timeout_s) {
    if (argv_in.empty()) return std::nullopt;
    const char* path = std::getenv("PATH");
    std::string exe = find_exe(argv_in[0], path ? path : "");
    if (exe.empty()) return std::nullopt;
    UniqueFd rd, wr;
    if (!make_pipe(rd, wr)) return std::nullopt;
    SpawnSpec spec;
    spec.argv = argv_in;
    spec.argv[0] = exe;
    spec.stdout_fd = wr.get();
    int err = 0;
    pid_t pid = spawn_process(spec, err);
    wr.reset();
    if (pid < 0) return std::nullopt;
    std::string data;
    double deadline = mono_s() + timeout_s;
    bool timed_out = false;
    for (;;) {
        int left = static_cast<int>((deadline - mono_s()) * 1000);
        if (left <= 0) {
            timed_out = true;
            break;
        }
        struct pollfd pfd {rd.get(), POLLIN, 0};
        int r = poll(&pfd, 1, left);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            timed_out = r == 0;
            break;
        }
        char buf[4096];
        ssize_t n = read(rd.get(), buf, sizeof buf);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        data.append(buf, static_cast<size_t>(n));
        if (data.size() > (16u << 20)) {  // ffprobe never prints that much
            timed_out = true;
            break;
        }
    }
    rd.reset();
    if (timed_out) kill(pid, SIGKILL);
    int st = 0;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {
    }
    if (timed_out || !WIFEXITED(st) || WEXITSTATUS(st) != 0) return std::nullopt;
    return data;
}

}  // namespace aibox
