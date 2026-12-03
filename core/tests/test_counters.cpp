#include "helpers.hpp"

// Ports of runner/tests/test_counters.py: §8.2 per-minute counters (line_cross in/out, crowd max/avg, bucket rollover,
// spool/resend) and the LiveView counter texts.
#include <dirent.h>

#include <cmath>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "api.hpp"
#include "liveview.hpp"
#include "util.hpp"

using namespace t;

static const long long CNT_M0 = bucket_of(T0) + BUCKET_MS;  // a minute boundary after T0

static json cnt_line() { return json::array({json{{"x", 0.0}, {"y", 0.5}}, json{{"x", 1.0}, {"y", 0.5}}}); }

template <class R>
static std::unique_ptr<R> cnt_mk(const char* type, const json& config, json rid = 7,
                                 std::shared_ptr<CounterStore> store = nullptr) {
    auto r = mkr<R>(type, config, rid);
    if (store) r->counters = store;
    return r;
}

// frames moving a person across y=0.5 (down = A->B for a left-to-right line)
static std::vector<Frame> cnt_walk(int track, bool down = true, int n = 6) {
    std::vector<Frame> out;
    for (int i = 0; i < n; ++i) {
        int k = down ? i : n - 1 - i;
        out.push_back({person(track, 0.5, 0.3 + 0.08 * k)});
    }
    return out;
}

// number of *.json files in dir (0 when it does not exist)
static int cnt_json_files(const std::string& dir) {
    DIR* d = opendir(dir.c_str());
    if (!d) return 0;
    int n = 0;
    while (dirent* e = readdir(d)) {
        std::string name = e->d_name;
        if (name.size() > 5 && name.compare(name.size() - 5, 5, ".json") == 0) ++n;
    }
    closedir(d);
    return n;
}

namespace {
struct CntSink {
    std::vector<json> calls;
    std::optional<ApiError> fail;
    CounterStore::Send fn() {
        return [this](const json& items) {
            if (fail) throw *fail;
            calls.push_back(items);
        };
    }
    std::vector<json> items() const {
        std::vector<json> out;
        for (const json& c : calls)
            for (const json& i : c) out.push_back(i);
        return out;
    }
};
}  // namespace

// ------------------------------------------------------------------ line_cross
TEST_CASE("line_cross_counts_both_directions_independent_of_cooldown") {
    auto store = std::make_shared<CounterStore>();
    // direction filter + long per-track cooldown: one event per person (track 1 crosses 3 times), every crossing counted
    auto r = cnt_mk<LineCross>("line_cross",
                               {{"create_events", true},
                                {"line", cnt_line()},
                                {"direction", "a_to_b"},
                                {"cooldown_s", 3600},
                                {"track_cooldown_s", 3600},
                                {"rebounce_s", 0}},
                               7, store);  // walk() turns around within a second
    std::vector<Event> ev;
    long long t = CNT_M0;
    auto run = [&](const std::vector<Frame>& frames) {
        auto e = run_frames(*r, frames, 10, t);
        ev.insert(ev.end(), e.begin(), e.end());
        t += 1000;
    };
    for (int i = 0; i < 3; ++i) {  // track 1 goes down/up 3 times
        run(cnt_walk(1, true));
        run(cnt_walk(1, false));
    }
    for (int k = 0; k < 4; ++k) run(cnt_walk(10 + k, true));  // 4 more people going down
    std::vector<int> tracks;
    for (const auto& e : ev) tracks.push_back(e.track.value_or(-1));
    CHECK(tracks == std::vector<int>{1, 10, 11, 12, 13});  // the rule cooldown no longer drops other people ...
    CHECK(r->counts == std::map<std::string, long long>{{"a_to_b", 7}, {"b_to_a", 3}});
    json items = store->take(std::nullopt, true);
    REQUIRE(items.size() == 1);
    json it = items[0];
    CHECK(it["rule_id"] == 7);  // ... counts are not
    CHECK(it["camera_id"] == 3);
    CHECK(it["in_count"] == 7);
    CHECK(it["out_count"] == 3);
    std::string bs = it["bucket_start"].get<std::string>();
    CHECK(bs == iso_minute(CNT_M0));
    CHECK(bs.size() >= 4);
    CHECK(bs.compare(bs.size() - 4, 4, ":00Z") == 0);
    CHECK(it["samples"] == 0);
    CHECK(it["max_count"] == 0);
    CHECK(r->texts == std::vector<std::string>{r->name + ": Vào 7 · Ra 3"});
    CHECK(store->take(std::nullopt, true).empty());  // taken once only
}

TEST_CASE("line_cross_held_boxes_do_not_count") {
    auto store = std::make_shared<CounterStore>();
    auto r = cnt_mk<LineCross>("line_cross", {{"line", cnt_line()}}, 7, store);
    std::vector<Frame> frames;
    for (int i = 0; i < 6; ++i) frames.push_back({person(1, 0.5, 0.3 + 0.08 * i, 0.05, 0.2, 0.9, true)});
    run_frames(*r, frames, 10, CNT_M0);
    CHECK(store->take(std::nullopt, true).empty());
}

TEST_CASE("today_resets_at_local_midnight") {
    CounterStore store;
    store.add_cross(1, 3, CNT_M0, "a_to_b");
    store.add_cross(1, 3, CNT_M0, "b_to_a");
    CHECK(store.today(1, CNT_M0) == std::make_pair(1LL, 1LL));
    CHECK(store.today(1, CNT_M0 + 86400000) == std::make_pair(0LL, 0LL));
    store.add_cross(1, 3, CNT_M0 + 86400000, "a_to_b");
    CHECK(store.today(1, CNT_M0 + 86400000) == std::make_pair(1LL, 0LL));
    // today_all (status -> dashboard): only today's entries
    store.add_cross(2, 3, CNT_M0, "a_to_b");
    json all = store.today_all(CNT_M0 + 86400000);
    REQUIRE(all.size() == 1);
    CHECK(all["1"]["in"] == 1);
    CHECK(all["1"]["out"] == 0);
}

// ------------------------------------------------------------------ crowd_count
TEST_CASE("crowd_max_avg_ignores_held") {
    auto store = std::make_shared<CounterStore>();
    auto r = cnt_mk<CrowdCount>("crowd_count", {{"polygon", square()}, {"max_count", 10}}, 7, store);
    const std::vector<int> counts = {1, 3, 2, 4, 0};
    std::vector<Frame> frames;
    for (int n : counts) {
        Frame f;
        for (int i = 0; i < n; ++i) f.push_back(person(i, 0.3 + 0.05 * i));
        f.push_back(person(50, 0.5, 0.5, 0.05, 0.2, 0.9, true));  // held inside + one outside: never counted
        f.push_back(person(60, 0.05));
        frames.push_back(f);
    }
    run_frames(*r, frames, 10, CNT_M0);
    json items = store->take(std::nullopt, true);
    REQUIRE(items.size() == 1);
    json it = items[0];
    CHECK(it["max_count"] == 4);
    CHECK(it["samples"] == 5);
    CHECK(std::fabs(it["avg_count"].get<double>() - 10.0 / 5) < 1e-6);
    CHECK(it["in_count"] == 0);
    CHECK(it["out_count"] == 0);
    REQUIRE(!r->texts.empty());
    CHECK(r->texts[0].find("Trong vùng") != std::string::npos);
}

TEST_CASE("bucket_rollover") {
    auto store = std::make_shared<CounterStore>("", nullptr, 5);
    auto r = cnt_mk<CrowdCount>("crowd_count", {{"polygon", square()}}, 8, store);
    run_frames(*r, rep({person(1)}, 10), 10, CNT_M0 + 50000);                              // 50.0..50.9 s -> minute 0
    run_frames(*r, rep({person(1), person(2, 0.4)}, 20), 10, CNT_M0 + BUCKET_MS + 1000);  // minute 1
    // minute 0 not complete before its end + grace
    CHECK(store->take(CNT_M0 + BUCKET_MS + 2000).empty());
    json done = store->take(CNT_M0 + BUCKET_MS + 6000);
    REQUIRE(done.size() == 1);
    CHECK(done[0]["bucket_start"] == iso_minute(CNT_M0));
    CHECK(done[0]["max_count"] == 1);
    CHECK(done[0]["samples"] == 10);
    json rest = store->take(CNT_M0 + 2 * BUCKET_MS + 6000);
    REQUIRE(rest.size() == 1);
    CHECK(rest[0]["bucket_start"] == iso_minute(CNT_M0 + BUCKET_MS));
    CHECK(rest[0]["max_count"] == 2);
    CHECK(rest[0]["avg_count"].get<double>() == 2.0);
    CHECK(rest[0]["samples"] == 20);
}

TEST_CASE("late_frame_for_flushed_minute_is_a_new_delta") {
    CounterStore store;
    store.add_cross(1, 3, CNT_M0 + 1000, "a_to_b");
    CHECK(store.take(CNT_M0 + 2 * BUCKET_MS).size() == 1);
    store.add_cross(1, 3, CNT_M0 + 59000, "a_to_b");  // late frame of the same minute
    json items = store.take(CNT_M0 + 2 * BUCKET_MS);
    REQUIRE(items.size() == 1);
    CHECK(items[0]["in_count"] == 1);  // only the new delta, never the 1st one again
}

// ------------------------------------------------------------------ spool / resend
TEST_CASE("spool_retry_and_mark_sent") {
    std::string d = tmpdir();
    {
        CntSink sink;
        std::string spool = d + "/counters";
        CounterStore store(spool, sink.fn());
        store.add_cross(1, 3, CNT_M0, "a_to_b");
        store.add_sample(2, 3, CNT_M0, 4);
        sink.fail = ApiError("down");  // API unreachable: stays spooled
        CHECK(store.flush(CNT_M0 + 2 * BUCKET_MS) == false);
        CHECK(cnt_json_files(spool + "/pending") == 1);
        store.add_cross(1, 3, CNT_M0 + BUCKET_MS, "b_to_a");  // next minute while still down
        CHECK(store.flush(CNT_M0 + 3 * BUCKET_MS) == false);
        CHECK(cnt_json_files(spool + "/pending") == 2);
        CHECK(sink.calls.empty());

        sink.fail.reset();  // API back: both files, oldest first, exactly once
        CHECK(store.flush(CNT_M0 + 4 * BUCKET_MS) == true);
        REQUIRE(sink.calls.size() == 2);
        CHECK(sink.calls[0].size() == 2);
        CHECK(sink.calls[1].size() == 1);
        auto items = sink.items();
        REQUIRE(items.size() == 3);
        const long long want[3][4] = {{1, 1, 0, 0}, {2, 0, 0, 4}, {1, 0, 1, 0}};
        for (int i = 0; i < 3; ++i) {
            CHECK(items[i]["rule_id"] == want[i][0]);
            CHECK(items[i]["in_count"] == want[i][1]);
            CHECK(items[i]["out_count"] == want[i][2]);
            CHECK(items[i]["max_count"] == want[i][3]);
        }
        CHECK(cnt_json_files(spool + "/pending") == 0);
        CHECK(cnt_json_files(spool + "/sent") == 2);
        store.flush(CNT_M0 + 5 * BUCKET_MS);
        CHECK(sink.calls.size() == 2);  // nothing resent
    }
    rm_rf(d);
}

TEST_CASE("spool_survives_restart_and_partial_flush") {
    std::string d = tmpdir();
    {
        CntSink sink;
        sink.fail = ApiError("down");
        CounterStore a(d, sink.fn());
        a.add_cross(1, 3, CNT_M0 + 5000, "a_to_b");
        a.flush(std::nullopt, true);  // shutdown: current partial minute spooled
        CounterStore b(d, sink.fn());  // "restart"
        CHECK(b.today(1, CNT_M0 + 6000) == std::make_pair(1LL, 0LL));  // today's live totals persisted
        sink.fail.reset();
        CHECK(b.flush() == true);
        auto items = sink.items();
        REQUIRE(items.size() == 1);
        CHECK(items[0]["in_count"] == 1);
    }
    rm_rf(d);
}

TEST_CASE("spool_drops_older_than_7_days_and_rejects_4xx") {
    std::string d = tmpdir();
    {
        CntSink sink;
        CounterStore store(d, sink.fn());
        std::string old = d + "/pending/0000000000001-1-000001.json";
        REQUIRE(write_file(old, json{{"created", wall_s() - 8 * 86400}, {"items", json::array({json{{"rule_id", 1}}})}}
                                    .dump()));
        store.add_cross(1, 3, CNT_M0, "a_to_b");
        sink.fail = ApiError("bad", 422);
        CHECK(store.flush(CNT_M0 + 2 * BUCKET_MS) == true);
        CHECK(!file_exists(old));
        CHECK(store.dropped.load() == 1);
        CHECK(cnt_json_files(d + "/rejected") == 1);
        CHECK(sink.calls.empty());
    }
    rm_rf(d);
}

TEST_CASE("unwritable_spool_keeps_items_in_memory") {
    std::string d = tmpdir();
    {
        CntSink sink;
        CounterStore store(d, sink.fn());
        store.add_cross(1, 3, CNT_M0, "a_to_b");
        store.add_sample(1, 3, CNT_M0, 3);
        store.add_sample(1, 3, CNT_M0, 1);
        store.write_hook = [](const json&) { return false; };  // disk full
        store.flush(CNT_M0 + 2 * BUCKET_MS);
        json items = store.take(std::nullopt, true);
        REQUIRE(items.size() == 1);
        json it = items[0];
        CHECK(it["in_count"] == 1);
        CHECK(it["max_count"] == 3);
        CHECK(it["avg_count"].get<double>() == 2.0);
        CHECK(it["samples"] == 2);
    }
    rm_rf(d);
}

// ------------------------------------------------------------------ LiveView texts
TEST_CASE("liveview_texts_include_live_counters") {
    auto store = std::make_shared<CounterStore>();
    std::shared_ptr<LineCross> line = cnt_mk<LineCross>("line_cross", {{"line", cnt_line()}}, 1, store);
    std::shared_ptr<CrowdCount> crowd =
        cnt_mk<CrowdCount>("crowd_count", {{"polygon", square()}, {"max_count", 5}}, 2, store);
    CameraRules rs("3", {line, crowd});
    LiveView lv;
    std::optional<json> payload;
    auto frames = cnt_walk(1, true);
    for (size_t i = 0; i < frames.size(); ++i) {
        Boxes msg = boxes_msg(CNT_M0 + static_cast<long long>(i) * 100, frames[i]);
        rs.on_boxes(msg);
        payload = lv.build(msg, &rs, static_cast<double>(i));
    }
    REQUIRE(payload.has_value());
    std::vector<std::string> texts;
    for (const json& t : (*payload)["texts"]) texts.push_back(t["text"].get<std::string>());
    CHECK(texts == std::vector<std::string>{line->name + ": Vào 1 · Ra 0", crowd->name + " · Trong vùng: 1/5"});
    REQUIRE(!(*payload)["texts"].empty());
    std::set<std::string> keys;
    for (auto k = (*payload)["texts"][0].begin(); k != (*payload)["texts"][0].end(); ++k) keys.insert(k.key());
    CHECK(keys == std::set<std::string>{"x", "y", "text", "color", "bgColor"});
}

// 2026-10-27: today's line counts per object class (LiveView counters -> Nx counter objects): reset at local midnight
// like the totals, persisted next to today.json
TEST_CASE("today_classes_reset_at_local_midnight_and_persist") {
    using CC = CounterStore::ClassCounts;
    std::string d = tmpdir();
    {
        CntSink sink;
        CounterStore a(d, sink.fn());
        a.add_cross(1, 3, CNT_M0, "a_to_b", "car");
        a.add_cross(1, 3, CNT_M0, "a_to_b", "car");
        a.add_cross(1, 3, CNT_M0, "b_to_a", "motorbike");
        a.add_cross(1, 3, CNT_M0, "a_to_b");  // no class: the totals only
        CHECK(a.today(1, CNT_M0) == std::make_pair(3LL, 1LL));
        CHECK(a.today_classes(1, CNT_M0) == CC{{"car", {2, 0}}, {"motorbike", {0, 1}}});
        CHECK(a.today_classes(2, CNT_M0).empty());
        CHECK(a.today_classes(1, CNT_M0 + 86400000).empty());  // next day
        a.flush(std::nullopt, true);
    }
    CounterStore b(d);  // "restart"
    CHECK(b.today_classes(1, CNT_M0 + 1000) == CC{{"car", {2, 0}}, {"motorbike", {0, 1}}});
    b.add_cross(1, 3, CNT_M0 + 86400000, "a_to_b", "bus");
    CHECK(b.today_classes(1, CNT_M0 + 86400000) == CC{{"bus", {1, 0}}});
    rm_rf(d);
}
