// Per-minute counters for reports (port of runner/aibox_runner/counters.py, ARCHITECTURE §8.2): line_cross in/out
// (+ per object class), crowd / queue / parking samples (max / avg), heatmap presence cells, per (rule, minute).
//
// Rules call add_cross / add_sample / add_heat from the engine reader thread; the core calls flush() every 60 s.
// Completed minute buckets are taken OUT of memory, written to <spool>/pending/*.json (atomic) and POSTed oldest
// first to /api/v1/runtime/counters. The API upserts by (rule_id, bucket_start) ADDING counts, so every delta is
// sent exactly once: a bucket lives in memory or in exactly one spool file, which moves to sent/ once the API took it
// (4xx -> rejected/). Pending files older than 7 days are dropped. Same spool format as the Python runner.
//
// Also keeps "today" line totals per rule (local midnight reset, persisted in today.json) for the LiveView texts, and
// the same per object class (today_classes.json) for the LiveView counters (Nx counter objects).
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "util.hpp"

namespace aibox {

constexpr long long BUCKET_MS = 60000;
constexpr size_t MAX_BUCKETS = 20000;  // (rule, minute) buckets in memory at most (C3 bound)
constexpr double COUNTERS_MAX_AGE_S = 7 * 86400.0;

long long bucket_of(long long ts_ms);
std::string iso_minute(long long bucket_ms);  // 2025-10-09T08:53:00Z
json rule_key(const json& id);                // "7" -> 7 (digits), other ids unchanged

struct Bucket {
    std::string camera_id;
    long long in_count = 0, out_count = 0, max_count = 0;
    double sum_count = 0.0;
    long long samples = 0;
    std::map<std::string, std::pair<long long, long long>> classes;  // cls -> (in, out)
    std::map<std::string, std::map<int, double>> heat;               // heatmap: cls -> {cell index: seconds}
    std::pair<int, int> grid{0, 0};                                  // heatmap grid (w, h)
    void merge(const Bucket& o);
};

using HeatCells = std::map<std::string, std::map<int, double>>;

class CounterStore {
public:
    using Send = std::function<void(const json& items)>;  // throws ApiError (4xx: not retryable) or anything
    explicit CounterStore(const std::string& spool_dir = "", Send send = nullptr, double grace_s = 5.0,
                          int keep_sent = 200, double max_age_s = COUNTERS_MAX_AGE_S);

    // intake (engine reader thread). direction a_to_b = in, b_to_a = out; cls feeds the per-class counts
    void add_cross(const json& rule_id, const json& camera_id, long long ts_ms, const std::string& direction,
                   const std::string& cls = "");
    void add_sample(const json& rule_id, const json& camera_id, long long ts_ms, double count);
    void add_heat(const json& rule_id, const json& camera_id, long long ts_ms, std::pair<int, int> grid,
                  const HeatCells& cells);
    std::pair<long long, long long> today(const json& rule_id, long long ts_ms);  // (in, out) since local midnight
    using ClassCounts = std::map<std::string, std::pair<long long, long long>>;  // cls -> (in, out)
    ClassCounts today_classes(const json& rule_id, long long ts_ms);          // per class, since local midnight
    // every rule's (in, out) of today, live (status -> dashboard: the minute buckets reach the API 1-2 min late):
    // {"<rule_id>": {"day": "YYYY-MM-DD", "in": n, "out": n}}
    json today_all(long long ts_ms);

    // flush (counter thread)
    json take(std::optional<long long> now_ms = std::nullopt, bool include_partial = false);  // API items
    bool flush(std::optional<long long> now_ms = std::nullopt, bool include_partial = false);
    bool upload_pending();
    json metrics();
    void restore(const json& items);  // put API items back into memory (spool write / upload failed)

    std::string spool;  // "" = memory only
    Send send;
    std::atomic<long long> uploaded{0}, failed{0}, dropped{0};  // flush thread writes, status / tests read
    // test hook: replaces the spool file writer (return false = write failed, like an OSError)
    std::function<bool(const json& items)> write_hook;

private:
    Bucket* bucket_locked(const json& rule_id, const json& camera_id, long long ts_ms);  // nullptr: MAX_BUCKETS reached
    static json item(const std::string& rule, long long bucket, const Bucket& b);
    bool write(const json& items);
    void save_today();
    void trim();

    long long grace_ms_;
    int keep_sent_;
    double max_age_s_;
    std::recursive_mutex mu_;
    std::mutex flush_mu_;
    std::map<std::pair<std::string, long long>, Bucket> buckets_;
    std::map<std::string, std::tuple<std::string, long long, long long>> today_;  // rule -> (day, in, out)
    std::map<std::string, std::pair<std::string, ClassCounts>> today_classes_;    // rule -> (day, per class)
    long long seq_ = 0;
    unsigned long long overflow_ = 0;
    std::string pending_, sent_, rejected_;
};

}  // namespace aibox
