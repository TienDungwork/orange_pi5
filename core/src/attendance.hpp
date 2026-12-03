// Face attendance records (port of runner/aibox_runner/attendance.py): first seen = check-in, last seen = check-out,
// per employee per local day; cumulative records persisted in <spool>/state.json (same format as the Python runner)
// and resent until the API accepted them.
#pragma once

#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>

#include "util.hpp"

namespace aibox {

extern const std::vector<std::string> ATTENDANCE_MODES;  // check_in, check_out, both

class AttendanceStore {
public:
    using Send = std::function<void(const json& items)>;  // throws ApiError (or anything) on failure
    explicit AttendanceStore(const std::string& spool_dir = "", Send send = nullptr, int keep_days = 3);

    // a recognised employee on a camera; true when this is the employee's first check-in of the day
    bool sight(const json& employee_id, const json& camera_id, long long ts_ms, const std::string& mode = "both",
               const json& rule_id = json(), bool new_track = true);
    void touch(const json& employee_id, const json& camera_id, long long ts_ms, const std::string& mode = "both");
    void set_first_event(const json& employee_id, long long ts_ms, const std::string& source_event_id);
    bool checked_in(const json& employee_id, long long ts_ms);
    // send every dirty record; true when nothing is left to send. `today` overrides the GC reference day (tests).
    bool flush(const std::optional<std::string>& gc_cut_day = std::nullopt);
    json metrics();

    // test / replay access
    std::map<std::string, json> records_copy();
    std::set<std::string> dirty_copy();

    Send send;
    int keep_days;

private:
    std::pair<std::string, json*> rec_locked(const json& employee_id, const std::string& day);
    void save();

    std::recursive_mutex mu_;
    std::mutex flush_mu_;
    std::map<std::string, json> records_;
    std::set<std::string> dirty_;
    long long uploaded_ = 0, failed_ = 0;
    std::string spool_;
};

json attendance_num(const json& v);  // _num: "12" -> 12, other values unchanged

}  // namespace aibox
