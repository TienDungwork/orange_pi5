// NpuHistory: per-minute samples of the engine's per-camera NPU ms/s, p95 of the window, reset on a new plan.
#include "helpers.hpp"
#include "npu_history.hpp"

using namespace t;

namespace {
// n minutes of 6 stat lines each (10 s apart) for camera "1" with plan sig, ms(i) on minute i
template <class F>
void feed(aibox::NpuHistory& h, double t0, int minutes, const std::string& sig, F ms, bool up = true) {
    for (int m = 0; m < minutes; ++m)
        for (int k = 0; k < 6; ++k)
            h.add(t0 + m * 60 + k * 10, {{"1", {ms(m), up}}}, {{"1", sig}});
}
}  // namespace

TEST_CASE("npu_history_p95_window_and_plan_reset") {
    aibox::NpuHistory h(100);
    CHECK(!h.report("1", "A"));
    feed(h, 6000.0, 121, "A", [](int m) { return double(m % 100); });  // 0..99, 0..19 + the closing minute
    auto r = h.report("1", "A");
    REQUIRE(r);
    CHECK((*r)["minutes"] == 100);  // window: the last 100 complete minutes
    CHECK((*r)["p95_ms"].get<double>() == doctest::Approx(94.0));
    CHECK(!h.report("1", "B"));  // another plan: no measurement for it
    // a minute with a stat line without frames (camera down) is no sample
    aibox::NpuHistory d(100);
    feed(d, 6000.0, 3, "A", [](int) { return 50.0; }, false);
    CHECK(!d.report("1", "A"));
    // the plan changes: history starts over
    feed(h, 6000.0 + 121 * 60, 3, "B", [](int) { return 7.0; });
    auto rb = h.report("1", "B");
    REQUIRE(rb);
    CHECK((*rb)["minutes"] == 2);
    CHECK((*rb)["p95_ms"].get<double>() == doctest::Approx(7.0));
    CHECK(!h.report("1", "A"));
    // persisted samples come back
    aibox::NpuHistory h2(100);
    h2.from_json(h.to_json());
    CHECK(h2.report("1", "B").value()["minutes"] == 2);
    // a camera no longer in the config is forgotten
    h2.add(20000, {}, {});
    CHECK(!h2.report("1", "B"));
}
