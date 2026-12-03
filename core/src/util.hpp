// Small helpers shared by aibox-core: Python-compatible value coercion (the runner's semantics are the spec),
// time formatting, base64, UTF-8 case folding, atomic files, a stop/wake signal and logging.
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <json.hpp>

namespace aibox {

using json = nlohmann::json;

// ------------------------------------------------------------------ Python coercion of JSON values
std::string py_str(const json& v);                 // str(v): 12 -> "12", "a" -> "a", null -> "None", true -> "True"
bool py_truthy(const json& v);                     // bool(v)
std::optional<double> py_float(const json& v);     // float(v), nullopt where Python raises
std::optional<long long> py_int(const json& v);    // int(v), nullopt where Python raises
double py_round(double x, int ndigits);            // round(x, n) (half-even on the decimal value, like CPython)
long long py_round_int(double x);                  // round(x) -> int (banker's rounding)
// numpy float32(x): a finite double beyond the float range becomes +-inf (the plain cast is undefined behaviour)
inline float to_f32(double x) {
    if (x > 3.4028234663852886e38) return __builtin_huge_valf();
    if (x < -3.4028234663852886e38) return -__builtin_huge_valf();
    return static_cast<float>(x);
}
const json* get(const json& obj, const char* key); // obj.get(key) (nullptr when missing / obj not a dict)
json get_or_null(const json& obj, const char* key);
std::string dumps(const json& v);                  // json.dumps(v, ensure_ascii=False) compact, one line
// `a or b` on JSON values
inline const json& py_or(const json& a, const json& b) { return py_truthy(a) ? a : b; }

// ------------------------------------------------------------------ time
double mono_s();                                   // time.monotonic()
double wall_s();                                   // time.time()
long long wall_ms();
std::string iso_utc(long long ts_ms);              // 2025-10-09T08:53:20.123Z
std::string iso_utc_now();
std::string local_day(long long ts_ms);            // YYYY-MM-DD (box local time)
std::string local_stamp(long long ts_ms);          // YYYY-MM-DD HH:MM:SS (box local time)
struct LocalTime {
    int weekday;  // 0 = Monday (datetime.weekday())
    int hour, minute;
};
LocalTime local_time(long long ts_ms);
std::string local_day_offset(int days_back);       // (now - days).strftime("%Y-%m-%d")

// ------------------------------------------------------------------ strings
std::string b64encode(const std::string& data);
std::string b64decode(const std::string& data);
std::string strip(const std::string& s);           // str.strip() (ASCII + common Unicode spaces)
std::string casefold(const std::string& s);        // str.casefold() for Latin / Vietnamese text
std::string safe_name(const std::string& s);       // re.sub(r"[^A-Za-z0-9._-]", "_", s)
bool starts_with(const std::string& s, const std::string& p);
bool ends_with(const std::string& s, const std::string& p);
std::vector<std::string> shlex_split(const std::string& s);

// ------------------------------------------------------------------ files
bool read_file(const std::string& path, std::string& out);
bool write_file(const std::string& path, const std::string& data);
// write `<dir>/.<name>.tmp` then rename to `<dir>/<name>` (readers never see half a file)
bool write_file_atomic(const std::string& dir, const std::string& name, const std::string& data);
bool make_dirs(const std::string& path);
bool file_exists(const std::string& path);
void unlink_quiet(const std::string& path);

// ------------------------------------------------------------------ threading
// threading.Event: set / clear / wait(timeout) -> is_set
class Signal {
public:
    void set();
    void clear();
    bool is_set() const;
    bool wait(double timeout_s);  // returns is_set() at wake-up
    void wait_forever();

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    bool flag_ = false;
};

// ------------------------------------------------------------------ logging
enum class LogLevel { Debug = 10, Info = 20, Warning = 30, Error = 40 };
void log_set_level(LogLevel lvl);
LogLevel log_level_from(const std::string& name);
bool log_enabled(LogLevel lvl);
void log_msg(LogLevel lvl, const char* logger, const std::string& msg);
void logf(LogLevel lvl, const char* logger, const char* fmt, ...) __attribute__((format(printf, 3, 4)));
// tests capture log lines through this hook (nullptr = stdout)
void log_set_sink(std::function<void(const std::string&)> sink);
void log_flush(double timeout_s = 2.0);  // wait until the queued log lines are written (exit)

}  // namespace aibox

#define LOGD(name, ...) ::aibox::logf(::aibox::LogLevel::Debug, name, __VA_ARGS__)
#define LOGI(name, ...) ::aibox::logf(::aibox::LogLevel::Info, name, __VA_ARGS__)
#define LOGW(name, ...) ::aibox::logf(::aibox::LogLevel::Warning, name, __VA_ARGS__)
#define LOGE(name, ...) ::aibox::logf(::aibox::LogLevel::Error, name, __VA_ARGS__)
