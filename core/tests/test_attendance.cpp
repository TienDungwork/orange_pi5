// Port of test_rules_v05.py test_attendance_store_flush_resend_and_persist (+ state.json compatibility).
#include "api.hpp"
#include "attendance.hpp"
#include "helpers.hpp"

using namespace t;

TEST_CASE("attendance_store_flush_resend_and_persist") {
    std::string dir = tmpdir();
    std::vector<json> calls;
    std::optional<ApiError> fail = ApiError("down", 503);
    auto send = [&](const json& items) {
        if (fail) throw *fail;
        calls.push_back(items);
    };
    AttendanceStore s(dir, send);
    CHECK(s.sight(11, 3, T0, "both", 5) == true);
    CHECK(s.sight(11, 3, T0 + 5000, "both") == false);
    CHECK(s.flush() == false);  // API down: kept dirty, persisted
    CHECK(!s.dirty_copy().empty());
    AttendanceStore s2(dir, send);  // runner restart
    CHECK(s2.dirty_copy() == std::set<std::string>{"11|" + local_day(T0)});
    fail.reset();
    CHECK(s2.flush() == true);
    CHECK(s2.dirty_copy().empty());
    const json& it = calls.back()[0];
    CHECK(it["employee_id"] == 11);
    CHECK(it["date"] == local_day(T0));
    CHECK(it["counts"] == json{{"3", 2}});
    CHECK(ends_with(it["first_seen"].get<std::string>(), "Z"));
    CHECK(it["last_seen"].get<std::string>() > it["first_seen"].get<std::string>());
    CHECK(it["rule_id"] == 5);
    CHECK(s2.flush() == true);
    CHECK(calls.size() == 1);  // nothing new
    // 4xx: dropped from the dirty set (resending the same body cannot succeed)
    s2.sight(12, 3, T0, "both");
    fail = ApiError("bad", 422);
    s2.flush();
    CHECK(s2.dirty_copy().empty());
    rm_rf(dir);
}

TEST_CASE("attendance state.json written by the Python runner is read") {
    std::string dir = tmpdir();
    std::string day = local_day(T0);
    json st = {{"records",
                {{"11|" + day,
                  {{"employee_id", 11}, {"date", day}, {"first_seen", T0}, {"last_seen", T0 + 1000}, {"first_camera_id", 3},
                   {"last_camera_id", 3}, {"first_event_id", "r1-cam3-t1-1"}, {"counts", {{"3", 1}}}, {"rule_id", 1}}}}},
              {"dirty", {"11|" + day, "99|x"}}};
    write_file(dir + "/state.json", st.dump());
    AttendanceStore s(dir);
    CHECK(s.dirty_copy() == std::set<std::string>{"11|" + day});  // unknown dirty keys dropped
    CHECK(s.checked_in(11, T0));
    CHECK(s.sight(11, 3, T0 + 2000, "both") == false);
    CHECK(s.records_copy()["11|" + day]["counts"]["3"] == 2);
    CHECK(attendance_num(json("12")) == 12);
    CHECK(attendance_num(json("a1")) == "a1");
    rm_rf(dir);
}
