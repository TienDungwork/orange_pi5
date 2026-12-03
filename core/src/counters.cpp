#include "counters.hpp"

#include <dirent.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <memory>

#include "api.hpp"

namespace aibox {

static const char* LOGN = "aibox.counters";

long long bucket_of(long long ts_ms) {
    long long q = ts_ms / BUCKET_MS;
    if (ts_ms % BUCKET_MS != 0 && ts_ms < 0) --q;  // Python floor division
    return q * BUCKET_MS;
}

std::string iso_minute(long long bucket_ms) {
    long long sec = bucket_ms / 1000;
    if (bucket_ms % 1000 != 0 && bucket_ms < 0) --sec;
    time_t t = static_cast<time_t>(sec);
    struct tm tm {};
    gmtime_r(&t, &tm);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02dZ", tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
                  tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

static bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
}

json rule_key(const json& id) {
    std::string s = py_str(id);
    if (all_digits(s) && s.size() < 19) return std::stoll(s);
    return id;
}

// "2025-10-09T08:53:00Z" -> epoch ms (UTC)
static std::optional<long long> parse_iso_minute(const std::string& s) {
    struct tm tm {};
    int Y, M, D, h, m, sec;
    if (std::sscanf(s.c_str(), "%4d-%2d-%2dT%2d:%2d:%2dZ", &Y, &M, &D, &h, &m, &sec) != 6) return std::nullopt;
    tm.tm_year = Y - 1900;
    tm.tm_mon = M - 1;
    tm.tm_mday = D;
    tm.tm_hour = h;
    tm.tm_min = m;
    tm.tm_sec = sec;
    return static_cast<long long>(timegm(&tm)) * 1000;
}

static std::vector<std::string> list_json(const std::string& dir) {  // sorted *.json names (no dot files)
    std::vector<std::string> out;
    std::unique_ptr<DIR, int (*)(DIR*)> d(opendir(dir.c_str()), &closedir);
    if (!d) return out;
    while (dirent* e = readdir(d.get())) {
        std::string n = e->d_name;
        if (n.empty() || n[0] == '.' || !ends_with(n, ".json")) continue;
        out.push_back(n);
    }
    std::sort(out.begin(), out.end());
    return out;
}

static bool move_file(const std::string& from, const std::string& folder, const std::string& name) {
    if (::rename(from.c_str(), (folder + "/" + name).c_str()) == 0) return true;
    if (::unlink(from.c_str()) == 0) return true;
    LOGE(LOGN, "cannot move/remove counter spool %s: may be resent", from.c_str());
    return false;
}

void Bucket::merge(const Bucket& o) {
    in_count += o.in_count;
    out_count += o.out_count;
    max_count = std::max(max_count, o.max_count);
    sum_count += o.sum_count;
    samples += o.samples;
    for (const auto& [cls, io] : o.classes) {
        auto& c = classes[cls];
        c.first += io.first;
        c.second += io.second;
    }
    if (!o.heat.empty()) {
        grid = o.grid;
        for (const auto& [cls, cells] : o.heat) {
            auto& h = heat[cls];
            for (const auto& [idx, v] : cells) h[idx] += v;
        }
    }
}

CounterStore::CounterStore(const std::string& spool_dir, Send s, double grace_s, int keep_sent, double max_age_s)
    : spool(spool_dir), send(std::move(s)), grace_ms_(static_cast<long long>(grace_s * 1000)), keep_sent_(keep_sent),
      max_age_s_(max_age_s) {
    if (spool.empty()) return;
    pending_ = spool + "/pending";
    sent_ = spool + "/sent";
    rejected_ = spool + "/rejected";
    for (const auto& d : {pending_, sent_, rejected_}) make_dirs(d);
    std::string text;
    if (read_file(spool + "/today.json", text)) {
        json raw = json::parse(text, nullptr, false);
        if (raw.is_object())
            for (auto it = raw.begin(); it != raw.end(); ++it) {
                const json& v = it.value();
                if (!v.is_array() || v.size() != 3) continue;
                today_[it.key()] = {py_str(v[0]), py_int(v[1]).value_or(0), py_int(v[2]).value_or(0)};
            }
    }
    // {rule: [day, {cls: [in, out]}]}
    if (read_file(spool + "/today_classes.json", text)) {
        json raw = json::parse(text, nullptr, false);
        if (raw.is_object())
            for (auto it = raw.begin(); it != raw.end(); ++it) {
                const json& v = it.value();
                if (!v.is_array() || v.size() != 2 || !v[1].is_object()) continue;
                ClassCounts cc;
                for (auto c = v[1].begin(); c != v[1].end(); ++c)
                    if (c.value().is_array() && c.value().size() == 2)
                        cc[c.key()] = {py_int(c.value()[0]).value_or(0), py_int(c.value()[1]).value_or(0)};
                today_classes_[it.key()] = {py_str(v[0]), cc};
            }
    }
}

// ------------------------------------------------------------------ intake
Bucket* CounterStore::bucket_locked(const json& rule_id, const json& camera_id, long long ts_ms) {
    auto key = std::make_pair(py_str(rule_id), bucket_of(ts_ms));
    auto it = buckets_.find(key);
    if (it == buckets_.end()) {
        // bound (C3): flushed every minute, so ~ rules x 1-2 buckets; frame times jumping around (a broken camera
        // clock) must not grow memory without limit - the sample is dropped (counted) instead
        if (buckets_.size() >= MAX_BUCKETS) {
            if (overflow_++ % 1000 == 0)
                LOGW(LOGN, "counter buckets full (%zu): sample of rule %s dropped", buckets_.size(), py_str(rule_id).c_str());
            return nullptr;
        }
        it = buckets_.emplace(key, Bucket{}).first;
        it->second.camera_id = py_str(camera_id);
    }
    return &it->second;
}

void CounterStore::add_cross(const json& rule_id, const json& camera_id, long long ts_ms, const std::string& direction,
                             const std::string& cls) {
    bool inbound = direction == "a_to_b";
    std::lock_guard<std::recursive_mutex> lk(mu_);
    if (Bucket* b = bucket_locked(rule_id, camera_id, ts_ms)) {
        (inbound ? b->in_count : b->out_count) += 1;
        if (!cls.empty()) {
            auto& c = b->classes[cls];
            (inbound ? c.first : c.second) += 1;
        }
    }
    std::string day = local_day(ts_ms);
    std::string rid = py_str(rule_id);
    auto it = today_.find(rid);
    if (it == today_.end() || std::get<0>(it->second) != day) it = today_.insert_or_assign(rid, std::make_tuple(day, 0LL, 0LL)).first;
    (inbound ? std::get<1>(it->second) : std::get<2>(it->second)) += 1;
    if (cls.empty()) return;
    auto& [cday, cc] = today_classes_[rid];
    if (cday != day) {
        cday = day;
        cc.clear();
    }
    auto& c = cc[cls];
    (inbound ? c.first : c.second) += 1;
}

void CounterStore::add_sample(const json& rule_id, const json& camera_id, long long ts_ms, double count) {
    if (!std::isfinite(count)) return;
    std::lock_guard<std::recursive_mutex> lk(mu_);
    Bucket* b = bucket_locked(rule_id, camera_id, ts_ms);
    if (!b) return;
    b->max_count = std::max(b->max_count, static_cast<long long>(std::max(-9e18, std::min(9e18, count))));
    b->sum_count += count;
    b->samples += 1;
}

void CounterStore::add_heat(const json& rule_id, const json& camera_id, long long ts_ms, std::pair<int, int> grid,
                            const HeatCells& cells) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    Bucket* b = bucket_locked(rule_id, camera_id, ts_ms);
    if (!b) return;
    b->grid = grid;
    const long long cells_n = static_cast<long long>(grid.first) * grid.second;
    for (const auto& [cls, add] : cells) {
        auto& h = b->heat[cls];
        for (const auto& [idx, v] : add)
            if (idx >= 0 && idx < cells_n) h[idx] += v;  // bounds: only cells of the grid
    }
}

std::pair<long long, long long> CounterStore::today(const json& rule_id, long long ts_ms) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto it = today_.find(py_str(rule_id));
    if (it == today_.end() || std::get<0>(it->second) != local_day(ts_ms)) return {0, 0};
    return {std::get<1>(it->second), std::get<2>(it->second)};
}

json CounterStore::today_all(long long ts_ms) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    const std::string day = local_day(ts_ms);
    json out = json::object();
    for (const auto& [rid, v] : today_)
        if (std::get<0>(v) == day) out[rid] = {{"day", day}, {"in", std::get<1>(v)}, {"out", std::get<2>(v)}};
    return out;
}

CounterStore::ClassCounts CounterStore::today_classes(const json& rule_id, long long ts_ms) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto it = today_classes_.find(py_str(rule_id));
    if (it == today_classes_.end() || it->second.first != local_day(ts_ms)) return {};
    return it->second.second;
}

// ------------------------------------------------------------------ flush
json CounterStore::item(const std::string& rule, long long bucket, const Bucket& b) {
    json it = {{"rule_id", rule_key(json(rule))},
               {"camera_id", rule_key(json(b.camera_id))},
               {"bucket_start", iso_minute(bucket)},
               {"in_count", b.in_count},
               {"out_count", b.out_count},
               {"max_count", b.max_count},
               {"avg_count", b.samples ? py_round(b.sum_count / static_cast<double>(b.samples), 3) : 0.0},
               {"samples", b.samples}};
    if (!b.classes.empty()) {
        json bc = json::object();
        for (const auto& [c, v] : b.classes) bc[c] = {{"in", v.first}, {"out", v.second}};
        it["by_class"] = bc;
    }
    if (!b.heat.empty()) {
        json cells = json::object();
        for (const auto& [c, cs] : b.heat) {
            json m = json::object();
            for (const auto& [i, v] : cs)
                if (v >= 0.005) m[std::to_string(i)] = py_round(v, 2);
            cells[c] = m;
        }
        it["heat"] = {{"grid", {b.grid.first, b.grid.second}}, {"cells", cells}};
    }
    return it;
}

json CounterStore::take(std::optional<long long> now_in, bool include_partial) {
    long long now_ms = now_in ? *now_in : wall_ms();
    std::vector<std::pair<std::pair<std::string, long long>, Bucket>> taken;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            if (include_partial || it->first.second + BUCKET_MS + grace_ms_ <= now_ms) {
                taken.emplace_back(it->first, std::move(it->second));
                it = buckets_.erase(it);
            } else {
                ++it;
            }
        }
    }
    std::stable_sort(taken.begin(), taken.end(), [](const auto& a, const auto& b) {
        return std::make_pair(a.first.second, a.first.first) < std::make_pair(b.first.second, b.first.first);
    });
    json out = json::array();
    for (const auto& [k, b] : taken) out.push_back(item(k.first, k.second, b));
    return out;
}

void CounterStore::restore(const json& items) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    for (const json& it : items) {
        auto ts = parse_iso_minute(py_str(get_or_null(it, "bucket_start")));
        if (!ts) continue;
        Bucket b;
        b.camera_id = py_str(get_or_null(it, "camera_id"));
        b.in_count = py_int(get_or_null(it, "in_count")).value_or(0);
        b.out_count = py_int(get_or_null(it, "out_count")).value_or(0);
        b.max_count = py_int(get_or_null(it, "max_count")).value_or(0);
        b.samples = py_int(get_or_null(it, "samples")).value_or(0);
        b.sum_count = py_float(get_or_null(it, "avg_count")).value_or(0.0) * static_cast<double>(b.samples);
        json bc = get_or_null(it, "by_class");
        if (bc.is_object())
            for (auto c = bc.begin(); c != bc.end(); ++c)
                b.classes[c.key()] = {py_int(get_or_null(c.value(), "in")).value_or(0),
                                      py_int(get_or_null(c.value(), "out")).value_or(0)};
        json heat = get_or_null(it, "heat");
        json cells = get_or_null(heat, "cells");
        if (py_truthy(cells) && cells.is_object()) {
            json g = get_or_null(heat, "grid");
            if (g.is_array() && g.size() == 2) b.grid = {static_cast<int>(py_int(g[0]).value_or(0)), static_cast<int>(py_int(g[1]).value_or(0))};
            for (auto c = cells.begin(); c != cells.end(); ++c) {
                if (!c.value().is_object()) continue;
                for (auto i = c.value().begin(); i != c.value().end(); ++i) {
                    auto idx = py_int(json(i.key()));  // a bad key is skipped (std::stol threw)
                    if (idx && *idx >= 0 && *idx < (1LL << 30)) b.heat[c.key()][static_cast<int>(*idx)] = py_float(i.value()).value_or(0.0);
                }
            }
        }
        if (Bucket* dst = bucket_locked(get_or_null(it, "rule_id"), get_or_null(it, "camera_id"), *ts)) dst->merge(b);
    }
}

bool CounterStore::flush(std::optional<long long> now_ms, bool include_partial) {
    std::lock_guard<std::mutex> fl(flush_mu_);
    json items = take(now_ms, include_partial);
    if (spool.empty()) {
        if (!items.empty() && send) {
            try {
                send(items);
                uploaded += static_cast<long long>(items.size());
            } catch (const std::exception& exc) {
                LOGW(LOGN, "counter upload failed (%s); kept in memory", exc.what());
                restore(items);
                return false;
            }
        }
        return true;
    }
    if (!items.empty() && !write(items)) {
        LOGE(LOGN, "counter spool write failed; kept in memory");
        restore(items);
    }
    save_today();
    return upload_pending();
}

bool CounterStore::write(const json& items) {
    if (write_hook) return write_hook(items);
    ++seq_;
    double created = wall_s();
    char name[96];
    std::snprintf(name, sizeof name, "%013lld-%d-%06lld.json", static_cast<long long>(created * 1000),
                  static_cast<int>(getpid()), seq_);
    return write_file_atomic(pending_, name, dumps(json{{"created", created}, {"items", items}}));
}

void CounterStore::save_today() {
    json data = json::object(), classes = json::object();
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        for (const auto& [rid, t] : today_) data[rid] = {std::get<0>(t), std::get<1>(t), std::get<2>(t)};
        for (const auto& [rid, t] : today_classes_) {
            json cc = json::object();
            for (const auto& [cls, n] : t.second) cc[cls] = {n.first, n.second};
            classes[rid] = {t.first, cc};
        }
    }
    write_file_atomic(spool, "today.json", data.dump());
    write_file_atomic(spool, "today_classes.json", classes.dump());
}

bool CounterStore::upload_pending() {
    if (spool.empty()) return true;
    auto files = list_json(pending_);  // name = creation ms: oldest first
    double now = wall_s();
    for (const auto& name : files) {
        std::string path = pending_ + "/" + name;
        json items;
        double created = 0;
        try {
            std::string text;
            if (!read_file(path, text)) throw std::runtime_error("unreadable");
            json doc = json::parse(text);
            json c = get_or_null(doc, "created");
            if (py_truthy(c)) {
                created = py_float(c).value_or(0.0);
            } else {
                struct stat st {};
                created = stat(path.c_str(), &st) == 0 ? static_cast<double>(st.st_mtime) : now;
            }
            items = doc.at("items");
            if (!items.is_array()) throw std::runtime_error("items is not a list");
        } catch (const std::exception& exc) {
            LOGE(LOGN, "bad counter spool file %s (%s) -> rejected", name.c_str(), exc.what());
            move_file(path, rejected_, name);
            continue;
        }
        if (now - created > max_age_s_) {
            LOGW(LOGN, "dropping counter spool %s (older than %.0f days)", name.c_str(), max_age_s_ / 86400);
            dropped += static_cast<long long>(items.size());
            unlink_quiet(path);
            continue;
        }
        if (!send) return false;
        try {
            send(items);
        } catch (const ApiError& exc) {
            ++failed;
            if (exc.retryable()) {
                LOGW(LOGN, "counter upload failed (%s); %zu file(s) pending", exc.what(), files.size());
                return false;
            }
            LOGE(LOGN, "counters rejected by API (%s): %s -> rejected/", exc.what(), exc.body.c_str());
            move_file(path, rejected_, name);
            continue;
        } catch (const std::exception& exc) {
            ++failed;
            LOGW(LOGN, "counter upload failed (%s); %zu file(s) pending", exc.what(), files.size());
            return false;
        }
        uploaded += static_cast<long long>(items.size());
        move_file(path, sent_, name);  // mark sent: never resent
        trim();
    }
    return true;
}

void CounterStore::trim() {
    auto files = list_json(sent_);
    if (static_cast<int>(files.size()) <= keep_sent_) return;
    for (size_t i = 0; i < files.size() - static_cast<size_t>(keep_sent_); ++i) unlink_quiet(sent_ + "/" + files[i]);
}

json CounterStore::metrics() {
    size_t mem;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        mem = buckets_.size();
    }
    size_t pending = spool.empty() ? 0 : list_json(pending_).size();
    return {{"buckets", mem}, {"pending_files", pending}, {"uploaded", uploaded.load()}, {"failed", failed.load()}, {"dropped", dropped.load()}};
}

}  // namespace aibox
