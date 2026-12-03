#include "util.hpp"

#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <thread>
#include <utility>
#include <limits>
#include <memory>
#include <sstream>

namespace aibox {

// ------------------------------------------------------------------ Python coercion
std::string py_str(const json& v) {
    switch (v.type()) {
        case json::value_t::null: return "None";
        case json::value_t::boolean: return v.get<bool>() ? "True" : "False";
        case json::value_t::string: return v.get<std::string>();
        case json::value_t::number_integer: return std::to_string(v.get<long long>());
        case json::value_t::number_unsigned: return std::to_string(v.get<unsigned long long>());
        case json::value_t::number_float: {
            double d = v.get<double>();
            if (std::isnan(d)) return "nan";
            if (std::isinf(d)) return d > 0 ? "inf" : "-inf";
            std::string s = v.dump();  // shortest round-trip repr, like Python's repr(float)
            return s;
        }
        default: return v.dump();
    }
}

bool py_truthy(const json& v) {
    switch (v.type()) {
        case json::value_t::null: return false;
        case json::value_t::boolean: return v.get<bool>();
        case json::value_t::string: return !v.get_ref<const std::string&>().empty();
        case json::value_t::number_integer: return v.get<long long>() != 0;
        case json::value_t::number_unsigned: return v.get<unsigned long long>() != 0;
        case json::value_t::number_float: return v.get<double>() != 0.0;
        case json::value_t::array:
        case json::value_t::object: return !v.empty();
        default: return false;
    }
}

std::optional<double> py_float(const json& v) {
    switch (v.type()) {
        case json::value_t::boolean: return v.get<bool>() ? 1.0 : 0.0;
        case json::value_t::number_integer:
        case json::value_t::number_unsigned:
        case json::value_t::number_float: return v.get<double>();
        case json::value_t::string: {
            std::string s = strip(v.get<std::string>());
            if (s.empty()) return std::nullopt;
            std::string t;
            for (char c : s)
                if (c != '_') t += c;
            char* end = nullptr;
            errno = 0;
            double d = std::strtod(t.c_str(), &end);
            if (end == t.c_str() || *end != '\0') return std::nullopt;
            if (t.find('x') != std::string::npos || t.find('X') != std::string::npos) return std::nullopt;  // no hex
            return d;
        }
        default: return std::nullopt;
    }
}

std::optional<long long> py_int(const json& v) {
    switch (v.type()) {
        case json::value_t::boolean: return v.get<bool>() ? 1 : 0;
        case json::value_t::number_integer: return v.get<long long>();
        case json::value_t::number_unsigned: {
            unsigned long long u = v.get<unsigned long long>();
            if (u > static_cast<unsigned long long>(std::numeric_limits<long long>::max())) return std::nullopt;
            return static_cast<long long>(u);
        }
        case json::value_t::number_float: {
            double d = v.get<double>();
            // outside the long long range the cast is undefined behaviour (Python would make a big int)
            if (!std::isfinite(d) || std::fabs(d) >= 9.2e18) return std::nullopt;
            return static_cast<long long>(std::trunc(d));
        }
        case json::value_t::string: {
            std::string s = strip(v.get<std::string>());
            if (s.empty()) return std::nullopt;
            size_t i = (s[0] == '-' || s[0] == '+') ? 1 : 0;
            if (i >= s.size()) return std::nullopt;
            for (size_t j = i; j < s.size(); ++j)
                if (!(std::isdigit(static_cast<unsigned char>(s[j])) || s[j] == '_')) return std::nullopt;
            std::string t;
            for (char c : s)
                if (c != '_') t += c;
            errno = 0;
            long long r = std::strtoll(t.c_str(), nullptr, 10);
            if (errno == ERANGE) return std::nullopt;
            return r;
        }
        default: return std::nullopt;
    }
}

double py_round(double x, int nd) {
    if (!std::isfinite(x)) return x;
    char buf[64];
    // glibc printf rounds the exact binary value half-even, as CPython's round(x, n) does
    std::snprintf(buf, sizeof buf, "%.*f", nd, x);
    return std::strtod(buf, nullptr);
}

long long py_round_int(double x) {
    if (std::isnan(x)) return 0;
    double r = std::nearbyint(x);
    if (r >= 9.2e18) return std::numeric_limits<long long>::max();
    if (r <= -9.2e18) return std::numeric_limits<long long>::min();
    return static_cast<long long>(r);
}

const json* get(const json& obj, const char* key) {
    if (!obj.is_object()) return nullptr;
    auto it = obj.find(key);
    return it == obj.end() ? nullptr : &*it;
}

std::string dumps(const json& v) { return v.dump(-1, ' ', false, json::error_handler_t::replace); }

json get_or_null(const json& obj, const char* key) {
    const json* p = get(obj, key);
    return p ? *p : json();
}

// ------------------------------------------------------------------ time
double mono_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

double wall_s() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

long long wall_ms() { return static_cast<long long>(std::floor(wall_s() * 1000.0)); }

static void split_ms(long long ts_ms, time_t& sec, int& ms) {
    long long s = ts_ms / 1000;
    long long r = ts_ms % 1000;
    if (r < 0) {
        r += 1000;
        s -= 1;
    }
    sec = static_cast<time_t>(s);
    ms = static_cast<int>(r);
}

std::string iso_utc(long long ts_ms) {
    time_t sec;
    int ms;
    split_ms(ts_ms, sec, ms);
    struct tm tm {};
    gmtime_r(&sec, &tm);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec, ms);
    return buf;
}

std::string iso_utc_now() { return iso_utc(wall_ms()); }

static struct tm local_tm(long long ts_ms) {
    time_t sec;
    int ms;
    split_ms(ts_ms, sec, ms);
    struct tm tm {};
    localtime_r(&sec, &tm);
    return tm;
}

std::string local_day(long long ts_ms) {
    struct tm tm = local_tm(ts_ms);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
    return buf;
}

std::string local_stamp(long long ts_ms) {
    struct tm tm = local_tm(ts_ms);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

LocalTime local_time(long long ts_ms) {
    struct tm tm = local_tm(ts_ms);
    return LocalTime{(tm.tm_wday + 6) % 7, tm.tm_hour, tm.tm_min};
}

std::string local_day_offset(int days_back) {
    // datetime.now() - timedelta(days=n): naive local arithmetic (24 h steps on the wall clock)
    time_t now = time(nullptr);
    struct tm tm {};
    localtime_r(&now, &tm);
    tm.tm_mday -= days_back;
    tm.tm_isdst = -1;
    time_t t = mktime(&tm);
    localtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%d", &tm);
    return buf;
}

// ------------------------------------------------------------------ strings
static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string b64encode(const std::string& in) {
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    const auto* d = reinterpret_cast<const unsigned char*>(in.data());
    for (; i + 2 < in.size(); i += 3) {
        unsigned v = (d[i] << 16) | (d[i + 1] << 8) | d[i + 2];
        out += B64[(v >> 18) & 63];
        out += B64[(v >> 12) & 63];
        out += B64[(v >> 6) & 63];
        out += B64[v & 63];
    }
    if (i + 1 == in.size()) {
        unsigned v = d[i] << 16;
        out += B64[(v >> 18) & 63];
        out += B64[(v >> 12) & 63];
        out += "==";
    } else if (i + 2 == in.size()) {
        unsigned v = (d[i] << 16) | (d[i + 1] << 8);
        out += B64[(v >> 18) & 63];
        out += B64[(v >> 12) & 63];
        out += B64[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

std::string b64decode(const std::string& in) {
    struct Table {
        int t[256];
        Table() {
            for (int& x : t) x = -1;
            for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(B64[i])] = i;
            t[static_cast<unsigned char>('-')] = 62;  // urlsafe tolerated
            t[static_cast<unsigned char>('_')] = 63;
        }
    };
    static const Table T;  // thread-safe initialisation (C++11 magic statics)
    std::string out;
    out.reserve(in.size() * 3 / 4);
    unsigned v = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=') break;
        int t = T.t[c];
        if (t < 0) continue;  // whitespace / newlines
        v = ((v << 6) | static_cast<unsigned>(t)) & 0xFFFFFFu;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += static_cast<char>((v >> bits) & 0xFF);
        }
    }
    return out;
}

static bool is_space_ascii(unsigned char c) { return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f); }

std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    for (;;) {
        if (a < b && is_space_ascii(static_cast<unsigned char>(s[a]))) {
            ++a;
        } else if (a + 1 < b && static_cast<unsigned char>(s[a]) == 0xC2 && static_cast<unsigned char>(s[a + 1]) == 0xA0) {
            a += 2;
        } else {
            break;
        }
    }
    for (;;) {
        if (b > a && is_space_ascii(static_cast<unsigned char>(s[b - 1]))) {
            --b;
        } else if (b >= a + 2 && static_cast<unsigned char>(s[b - 2]) == 0xC2 &&
                   static_cast<unsigned char>(s[b - 1]) == 0xA0) {
            b -= 2;
        } else {
            break;
        }
    }
    return s.substr(a, b - a);
}

static void utf8_put(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

static uint32_t fold_cp(uint32_t c, bool& ss) {
    ss = false;
    if (c >= 'A' && c <= 'Z') return c + 32;
    if (c < 0x80) return c;
    if (c >= 0xC0 && c <= 0xDE && c != 0xD7) return c + 32;
    if (c == 0xDF || c == 0x1E9E) {
        ss = true;
        return c;
    }
    if (c == 0xB5) return 0x3BC;
    if ((c >= 0x100 && c <= 0x137) || (c >= 0x14A && c <= 0x177)) return (c % 2 == 0) ? c + 1 : c;
    if ((c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E)) return (c % 2 == 1) ? c + 1 : c;
    if (c == 0x178) return 0xFF;
    if (c == 0x17F) return 's';
    if (c == 0x1A0 || c == 0x1AF) return c + 1;  // Ơ Ư
    if (c >= 0x1E00 && c <= 0x1EFF && !(c >= 0x1E96 && c <= 0x1E9F)) return (c % 2 == 0) ? c + 1 : c;
    if (c >= 0x391 && c <= 0x3A9 && c != 0x3A2) return c + 32;
    if (c >= 0x410 && c <= 0x42F) return c + 32;
    if (c >= 0x400 && c <= 0x40F) return c + 80;
    return c;
}

std::string casefold(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        uint32_t cp;
        size_t n;
        if (c < 0x80) {
            cp = c;
            n = 1;
        } else if ((c >> 5) == 6 && i + 1 < s.size()) {
            cp = ((c & 0x1F) << 6) | (s[i + 1] & 0x3F);
            n = 2;
        } else if ((c >> 4) == 14 && i + 2 < s.size()) {
            cp = ((c & 0x0F) << 12) | ((s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            n = 3;
        } else if ((c >> 3) == 30 && i + 3 < s.size()) {
            cp = ((c & 0x07) << 18) | ((s[i + 1] & 0x3F) << 12) | ((s[i + 2] & 0x3F) << 6) | (s[i + 3] & 0x3F);
            n = 4;
        } else {
            out += s[i];
            ++i;
            continue;
        }
        bool ss;
        uint32_t f = fold_cp(cp, ss);
        if (ss)
            out += "ss";
        else
            utf8_put(out, f);
        i += n;
    }
    return out;
}

std::string safe_name(const std::string& s) {
    std::string out = s;
    for (char& c : out) {
        unsigned char u = static_cast<unsigned char>(c);
        if (!(std::isalnum(u) && u < 0x80) && c != '.' && c != '_' && c != '-') c = '_';
    }
    return out;
}

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }

bool ends_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

std::vector<std::string> shlex_split(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    bool have = false;
    size_t i = 0;
    while (i < s.size()) {
        char c = s[i];
        if (c == '\'') {
            have = true;
            ++i;
            while (i < s.size() && s[i] != '\'') cur += s[i++];
            ++i;
        } else if (c == '"') {
            have = true;
            ++i;
            while (i < s.size() && s[i] != '"') {
                if (s[i] == '\\' && i + 1 < s.size() && std::strchr("\\\"$`\n", s[i + 1])) {
                    cur += s[i + 1];
                    i += 2;
                } else {
                    cur += s[i++];
                }
            }
            ++i;
        } else if (c == '\\' && i + 1 < s.size()) {
            have = true;
            cur += s[i + 1];
            i += 2;
        } else if (std::isspace(static_cast<unsigned char>(c))) {
            if (have) out.push_back(cur);
            cur.clear();
            have = false;
            ++i;
        } else {
            have = true;
            cur += c;
            ++i;
        }
    }
    if (have) out.push_back(cur);
    return out;
}

// ------------------------------------------------------------------ files
bool read_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

bool write_file(const std::string& path, const std::string& data) {
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "wbe"), &std::fclose);
    if (!f) return false;
    bool ok = std::fwrite(data.data(), 1, data.size(), f.get()) == data.size();
    return (std::fclose(f.release()) == 0) && ok;
}

bool write_file_atomic(const std::string& dir, const std::string& name, const std::string& data) {
    std::string tmp = dir + "/." + name + ".tmp";
    if (!write_file(tmp, data)) {
        unlink_quiet(tmp);
        return false;
    }
    if (std::rename(tmp.c_str(), (dir + "/" + name).c_str()) != 0) {
        unlink_quiet(tmp);
        return false;
    }
    return true;
}

bool make_dirs(const std::string& path) {
    if (path.empty()) return false;
    std::string cur;
    size_t i = 0;
    if (path[0] == '/') {
        cur = "/";
        i = 1;
    }
    while (i <= path.size()) {
        size_t j = path.find('/', i);
        if (j == std::string::npos) j = path.size();
        std::string part = path.substr(i, j - i);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur += '/';
            cur += part;
            if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
        i = j + 1;
    }
    struct stat st {};
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool file_exists(const std::string& path) {
    struct stat st {};
    return stat(path.c_str(), &st) == 0;
}

void unlink_quiet(const std::string& path) {
    if (!path.empty()) ::unlink(path.c_str());
}

// ------------------------------------------------------------------ Signal
void Signal::set() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        flag_ = true;
    }
    cv_.notify_all();
}

void Signal::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    flag_ = false;
}

bool Signal::is_set() const {
    std::lock_guard<std::mutex> lk(mu_);
    return flag_;
}

bool Signal::wait(double timeout_s) {
    std::unique_lock<std::mutex> lk(mu_);
    if (timeout_s <= 0) return flag_;
    cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return flag_; });
    return flag_;
}

void Signal::wait_forever() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return flag_; });
}

// ------------------------------------------------------------------ logging
static std::atomic<int> g_level{static_cast<int>(LogLevel::Info)};
static std::mutex g_log_mu;
static std::function<void(const std::string&)> g_sink;

void log_set_level(LogLevel lvl) { g_level = static_cast<int>(lvl); }

LogLevel log_level_from(const std::string& name) {
    if (name == "DEBUG") return LogLevel::Debug;
    if (name == "WARNING" || name == "WARN") return LogLevel::Warning;
    if (name == "ERROR" || name == "CRITICAL") return LogLevel::Error;
    return LogLevel::Info;
}

bool log_enabled(LogLevel lvl) { return static_cast<int>(lvl) >= g_level.load(); }

void log_set_sink(std::function<void(const std::string&)> sink) {
    std::lock_guard<std::mutex> lk(g_log_mu);
    g_sink = std::move(sink);
}

// stdout is journald: when it falls behind (microSD writes) a blocking write stalls the thread that logs, the engine
// reader of every camera. Lines go through a bounded queue written by its own thread; a full queue drops (counted).
namespace {
class LogWriter {
public:
    static constexpr size_t MAX_LINES = 4096;
    LogWriter() : th_([this] { run(); }) { th_.detach(); }  // never destroyed: logging stays valid until exit
    void push(std::string line) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (q_.size() >= MAX_LINES) {
                ++dropped_;
                return;
            }
            q_.push_back(std::move(line));
        }
        cv_.notify_one();
    }
    void flush(double timeout_s) {
        std::unique_lock<std::mutex> lk(mu_);
        idle_.wait_for(lk, std::chrono::duration<double>(timeout_s), [&] { return q_.empty() && !writing_; });
    }

private:
    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return !q_.empty(); });
            std::deque<std::string> batch;
            batch.swap(q_);
            const size_t dropped = std::exchange(dropped_, 0);
            writing_ = true;
            lk.unlock();
            if (dropped) std::fprintf(stdout, "(%zu log lines dropped: stdout too slow)\n", dropped);
            for (const auto& l : batch) {
                std::fputs(l.c_str(), stdout);
                std::fputc('\n', stdout);
            }
            std::fflush(stdout);
            lk.lock();
            writing_ = false;
            if (q_.empty()) idle_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::deque<std::string> q_;
    size_t dropped_ = 0;
    bool writing_ = false;
    std::thread th_;
};

LogWriter& log_writer() {
    static LogWriter* w = new LogWriter();
    return *w;
}
}  // namespace

void log_flush(double timeout_s) { log_writer().flush(timeout_s); }

void log_msg(LogLevel lvl, const char* logger, const std::string& msg) {
    if (!log_enabled(lvl)) return;
    const char* name = lvl == LogLevel::Debug     ? "DEBUG"
                       : lvl == LogLevel::Info    ? "INFO"
                       : lvl == LogLevel::Warning ? "WARNING"
                                                  : "ERROR";
    struct timeval tv {};
    gettimeofday(&tv, nullptr);
    struct tm tm {};
    localtime_r(&tv.tv_sec, &tm);
    char ts[40];
    std::strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", &tm);
    char line_head[96];
    std::snprintf(line_head, sizeof line_head, "%s,%03d %s %s: ", ts, static_cast<int>(tv.tv_usec / 1000), name, logger);
    std::string line = std::string(line_head) + msg;
    {
        std::lock_guard<std::mutex> lk(g_log_mu);
        if (g_sink) {
            g_sink(line);
            return;
        }
    }
    log_writer().push(std::move(line));
}

void logf(LogLevel lvl, const char* logger, const char* fmt, ...) {
    if (!log_enabled(lvl)) return;
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    log_msg(lvl, logger, buf);
}

}  // namespace aibox
