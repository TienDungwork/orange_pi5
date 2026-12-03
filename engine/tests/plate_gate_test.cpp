// Unit checks of the plate read policy (src/plate_gate.hpp): per-track pacing, read budget / back-off, queue
// priority and the drop victim. Build: tests/build_fake.sh (plate_gate_test).
#include <cstdio>
#include <deque>
#include <vector>

#include "plate_gate.hpp"

using namespace aibox;

static int fails = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } \
    } while (0)

// a 20 fps track asking for a crop on every frame for `ms`; returns the crop times
static std::vector<double> run(const PlatePolicy& p, PlateTrack& pt, double t0, double ms, int text_every = 0) {
    std::vector<double> out;
    for (double t = t0; t < t0 + ms; t += 50) {
        if (!plate_due(p, pt, t)) continue;
        const int n = plate_take(pt, t);
        out.push_back(t);
        if (text_every > 0 && (n + 1) % text_every == 0) pt.reads++;
    }
    return out;
}

int main() {
    PlatePolicy p;  // 400 ms, 40 tries, 8 reads, 2 s back-off
    {   // first crop at once, then every interval (20 fps frames: 0, 400, 800, ...)
        PlateTrack pt;
        auto c = run(p, pt, 1000, 2000);
        CHECK(!c.empty() && c[0] == 1000);
        CHECK(c.size() == 5);
        for (size_t i = 1; i < c.size(); ++i) CHECK(c[i] - c[i - 1] == 400);
    }
    {   // 0.15 s with a zone: every 3rd frame (150 ms)
        PlatePolicy z = p;
        z.interval_ms = 150;
        PlateTrack pt;
        auto c = run(z, pt, 0, 1000);
        CHECK(c.size() == 7);  // 0 150 300 ... 900
    }
    {   // try budget: 40 crops at 400 ms, then one every 2 s (a parked car whose plate is never read)
        PlateTrack pt;
        auto c = run(p, pt, 0, 60000);
        CHECK(pt.tries == int(c.size()));
        CHECK(c[39] == 39 * 400.0);
        CHECK(c[40] - c[39] == 2000);
        CHECK(c.size() == 40 + size_t((60000 - 39 * 400.0 - 1) / 2000));
        // unbounded before: 150 crops in 60 s; now 62
        CHECK(c.size() < 70);
    }
    {   // read budget: a text on every crop -> 8 crops, then back-off
        PlateTrack pt;
        auto c = run(p, pt, 0, 10000, 1);
        CHECK(pt.reads >= 8);
        CHECK(c[7] == 7 * 400.0);
        CHECK(c[8] - c[7] == 2000);
    }
    {   // limits off (0): never backs off
        PlatePolicy u = p;
        u.max_tries = 0;
        u.max_reads = 0;
        PlateTrack pt;
        auto c = run(u, pt, 0, 60000, 1);
        CHECK(c.size() == 150);
    }
    {   // back-off never shortens a longer base interval
        PlatePolicy l = p;
        l.interval_ms = 5000;
        CHECK(plate_wait_ms(l, 100, 100) == 5000);
        CHECK(plate_wait_ms(p, 39, 7) == 400);
        CHECK(plate_wait_ms(p, 40, 0) == 2000);
        CHECK(plate_wait_ms(p, 0, 8) == 2000);
    }
    // priority: first crop of a vehicle 0, repeat without text 1, already read 2
    CHECK(plate_prio(0, 0) == 0);
    CHECK(plate_prio(3, 0) == 1);
    CHECK(plate_prio(0, 1) == 2);
    CHECK(plate_prio(5, 2) == 2);
    {   // queue kept sorted by priority, FIFO within one priority
        struct It { int prio, id; };
        std::deque<It> q;
        auto push = [&](int prio, int id) {
            auto pr = [&](size_t i) { return q[i].prio; };
            q.insert(q.begin() + long(prio_insert_pos(q.size(), prio, pr)), It{prio, id});
        };
        push(2, 1); push(1, 2); push(0, 3); push(1, 4); push(0, 5); push(2, 6);
        std::vector<int> ids;
        for (auto& i : q) ids.push_back(i.id);
        CHECK((ids == std::vector<int>{3, 5, 2, 4, 1, 6}));
        auto pr = [&](size_t i) { return q[i].prio; };
        // full queue: an incoming first crop drops the oldest "already read" crop
        CHECK(prio_victim(q.size(), 0, pr) == 4);  // id 1
        // an incoming "already read" crop drops the oldest queued one of its own priority
        CHECK(prio_victim(q.size(), 2, pr) == 4);
        // no "already read" crops queued: an incoming one is dropped itself
        std::deque<It> f{{0, 1}, {0, 2}, {1, 3}};
        auto pf = [&](size_t i) { return f[i].prio; };
        CHECK(prio_victim(f.size(), 2, pf) == f.size());
        CHECK(prio_victim(f.size(), 1, pf) == 2);
        CHECK(prio_victim(f.size(), 0, pf) == 2);
        // only first crops queued: an incoming first crop drops the oldest (old behaviour)
        std::deque<It> g{{0, 1}, {0, 2}};
        auto pg = [&](size_t i) { return g[i].prio; };
        CHECK(prio_victim(g.size(), 0, pg) == 0);
        // never-dropped items (prio < 0)
        std::deque<It> r{{-1, 1}};
        auto prr = [&](size_t i) { return r[i].prio; };
        CHECK(prio_victim(r.size(), 0, prr) == r.size());
    }
    if (fails) { std::printf("%d failure(s)\n", fails); return 1; }
    std::printf("plate_gate_test: all checks passed\n");
    return 0;
}
