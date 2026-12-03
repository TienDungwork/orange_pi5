#include "attendance.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>

#include "api.hpp"
#include "protocol.hpp"

namespace aibox {

static const char* LOGN = "aibox.attendance";

const std::vector<std::string> ATTENDANCE_MODES = {"check_in", "check_out", "both"};

json attendance_num(const json& v) {
    std::string s = py_str(v);
    size_t i = 0;
    while (i < s.size() && s[i] == '-') ++i;
    if (i < s.size() && std::all_of(s.begin() + static_cast<long>(i), s.end(), [](char c) { return c >= '0' && c <= '9'; })) {
        if (i > 1) return v;  // int("--5") raises in Python; keep the value
        errno = 0;
        long long n = std::strtoll(s.c_str(), nullptr, 10);
        if (errno == ERANGE) return v;  // beyond 64 bits (Python: a big int): keep the text
        return n;
    }
    return v;
}

static std::optional<std::string> iso_opt(const json& v) {
    if (v.is_null()) return std::nullopt;
    auto i = py_int(v);
    if (!i) return std::nullopt;
    return iso_utc(*i);
}

AttendanceStore::AttendanceStore(const std::string& spool_dir, Send s, int kd)
    : send(std::move(s)), keep_days(kd), spool_(spool_dir) {
    if (spool_.empty()) return;
    make_dirs(spool_);
    std::string text;
    if (!read_file(spool_ + "/state.json", text)) return;
    json raw = json::parse(text, nullptr, false);
    if (raw.is_discarded() || !raw.is_object()) return;
    json recs = get_or_null(raw, "records");
    if (recs.is_object())
        for (auto it = recs.begin(); it != recs.end(); ++it)
            if (it.value().is_object()) records_[it.key()] = it.value();
    json dirty = get_or_null(raw, "dirty");
    if (dirty.is_array())
        for (const json& k : dirty) {
            std::string key = py_str(k);
            if (records_.count(key)) dirty_.insert(key);
        }
}

std::pair<std::string, json*> AttendanceStore::rec_locked(const json& employee_id, const std::string& day) {
    std::string key = py_str(employee_id) + "|" + day;
    auto it = records_.find(key);
    if (it == records_.end()) {
        json rec = {{"employee_id", attendance_num(employee_id)},
                    {"date", day},
                    {"first_seen", nullptr},
                    {"last_seen", nullptr},
                    {"first_camera_id", nullptr},
                    {"last_camera_id", nullptr},
                    {"first_event_id", nullptr},
                    {"counts", json::object()},
                    {"rule_id", nullptr}};
        it = records_.emplace(key, std::move(rec)).first;
    }
    return {key, &it->second};
}

bool AttendanceStore::sight(const json& employee_id, const json& camera_id, long long ts_ms, const std::string& mode_in,
                            const json& rule_id, bool new_track) {
    std::string mode = std::find(ATTENDANCE_MODES.begin(), ATTENDANCE_MODES.end(), mode_in) != ATTENDANCE_MODES.end()
                           ? mode_in
                           : "both";
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto [key, rec] = rec_locked(employee_id, local_day(ts_ms));
    bool first = false;
    json& fs = (*rec)["first_seen"];
    const std::optional<long long> fs_v = py_int(fs);
    if ((mode == "check_in" || mode == "both") && (!fs_v || ts_ms < *fs_v)) {
        first = fs.is_null();
        fs = ts_ms;
        (*rec)["first_camera_id"] = attendance_num(camera_id);
    }
    json& ls = (*rec)["last_seen"];
    const std::optional<long long> ls_v = py_int(ls);
    if ((mode == "check_out" || mode == "both") && (!ls_v || ts_ms > *ls_v)) {
        ls = ts_ms;
        (*rec)["last_camera_id"] = attendance_num(camera_id);
    }
    if (new_track) {
        std::string cam = py_str(camera_id);
        json& counts = (*rec)["counts"];
        long long n = counts.contains(cam) ? py_int(counts[cam]).value_or(0) : 0;
        counts[cam] = n + 1;
    }
    if (!rule_id.is_null()) (*rec)["rule_id"] = attendance_num(rule_id);
    dirty_.insert(key);
    return first;
}

void AttendanceStore::touch(const json& employee_id, const json& camera_id, long long ts_ms, const std::string& mode) {
    if (mode == "check_out" || mode == "both") sight(employee_id, camera_id, ts_ms, "check_out", json(), false);
}

void AttendanceStore::set_first_event(const json& employee_id, long long ts_ms, const std::string& sid) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto [key, rec] = rec_locked(employee_id, local_day(ts_ms));
    const json& fs = (*rec)["first_seen"];
    if ((!fs.is_null() && py_int(fs) == ts_ms) || (*rec)["first_event_id"].is_null()) {
        (*rec)["first_event_id"] = sid;
        dirty_.insert(key);
    }
}

bool AttendanceStore::checked_in(const json& employee_id, long long ts_ms) {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    auto it = records_.find(py_str(employee_id) + "|" + local_day(ts_ms));
    return it != records_.end() && !it->second["first_seen"].is_null();
}

void AttendanceStore::save() {
    if (spool_.empty()) return;
    std::string data;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        json recs = json::object();
        for (const auto& [k, v] : records_) recs[k] = v;
        json dirty = json::array();
        for (const auto& k : dirty_) dirty.push_back(k);  // std::set: sorted
        data = dumps(json{{"records", recs}, {"dirty", dirty}});
    }
    if (!write_file_atomic(spool_, "state.json", data)) LOGE(LOGN, "attendance state not saved: write failed");
}

bool AttendanceStore::flush(const std::optional<std::string>& cut_override) {
    std::lock_guard<std::mutex> flk(flush_mu_);
    std::vector<std::string> keys;
    json items = json::array();
    std::map<std::string, json> snapshot;
    {
        std::lock_guard<std::recursive_mutex> lk(mu_);
        std::string cut = cut_override.value_or(local_day_offset(keep_days));
        for (auto it = records_.begin(); it != records_.end();) {
            std::string date = py_str(get_or_null(it->second, "date"));
            if (date < cut && !dirty_.count(it->first))
                it = records_.erase(it);
            else
                ++it;
        }
        for (const auto& k : dirty_) {  // sorted
            keys.push_back(k);
            json item = records_[k];
            auto fs = iso_opt(item["first_seen"]);
            auto ls = iso_opt(item["last_seen"]);
            item["first_seen"] = fs ? json(*fs) : json();
            item["last_seen"] = ls ? json(*ls) : json();
            items.push_back(item);
            snapshot[k] = records_[k];
        }
    }
    bool ok = true;
    if (!items.empty() && send) {
        try {
            for (size_t i = 0; i < items.size(); i += 500) {
                json chunk = json::array();
                for (size_t j = i; j < std::min(items.size(), i + 500); ++j) chunk.push_back(items[j]);
                send(chunk);
            }
            {
                std::lock_guard<std::recursive_mutex> lk(mu_);
                uploaded_ += static_cast<long long>(items.size());
                for (const auto& k : keys) {  // a record changed while sending stays dirty
                    auto it = records_.find(k);
                    if (it != records_.end() && it->second == snapshot[k]) dirty_.erase(k);
                }
            }
        } catch (const std::exception& exc) {
            std::lock_guard<std::recursive_mutex> lk(mu_);
            failed_ += 1;
            ok = false;
            const auto* api = dynamic_cast<const ApiError*>(&exc);
            if (!api || api->retryable()) {
                LOGW(LOGN, "attendance upload failed (%s); %zu record(s) kept", exc.what(), items.size());
            } else {  // the API rejects this payload: resending it cannot succeed
                LOGE(LOGN, "attendance rejected by API (%s): %s", exc.what(), api->body.c_str());
                for (const auto& k : keys) dirty_.erase(k);
            }
        }
    } else if (!items.empty()) {
        ok = false;
    }
    save();
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return ok && dirty_.empty();
}

json AttendanceStore::metrics() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return {{"records", records_.size()}, {"dirty", dirty_.size()}, {"uploaded", uploaded_}, {"failed", failed_}};
}

std::map<std::string, json> AttendanceStore::records_copy() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return records_;
}

std::set<std::string> AttendanceStore::dirty_copy() {
    std::lock_guard<std::recursive_mutex> lk(mu_);
    return dirty_;
}

}  // namespace aibox
