// Unit checks of the vehicle attribute policy (src/attr_gate.hpp): qualifying boxes, score, the closest-view send
// (full view / settled / max wait), once per track, the single retry, the end-of-track fallback and the bounds. Build: tests/build_fake.sh
// (attr_gate_test) or the CMake target attr_gate_test.
#include <cstdio>
#include <memory>
#include <vector>

#include "attr_gate.hpp"

using namespace aibox;

static int fails = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } \
    } while (0)

static constexpr int W = 1920, H = 1080;
using Gate = AttrGate<std::shared_ptr<int>>;

// a w x h car box centred at (cx, cy)
static AttrBox car(float cx, float cy, float w, float h, float conf = 0.8f) {
    return AttrBox{cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, conf, false};
}

struct Run {
    Gate g;
    std::vector<Gate::Send> sent;
    int made = 0;
    Run(const AttrPolicy& p, std::atomic<int>* held = nullptr) : g(p, held) {}
    // offer a box; the crop handle carries `tag` so a test can tell which box was sent
    void offer(const std::string& key, const AttrBox& b, double now, int tag) {
        g.offer(key, b, W, H, now, [&] { ++made; return std::make_shared<int>(tag); });
    }
    void poll(double now) {
        g.poll(now, [&](Gate::Send&& s) { sent.push_back(std::move(s)); });
    }
};

int main() {
    AttrPolicy p;  // 96 px, conf 0.5, 0.5 % edge, aspect 2.5, full 224 px / settle 0.3 s / max 1.5 s, retry < 0.6 / 1.3x / 1 s, 2 tries, end 2 s / 64 px
    {   // qualify
        CHECK(attr_qualifies(p, car(960, 540, 200, 150), W, H));
        CHECK(attr_qualifies(p, car(960, 540, 96, 96), W, H));
        CHECK(!attr_qualifies(p, car(960, 540, 200, 95), W, H));          // short side < 96
        CHECK(!attr_qualifies(p, car(960, 540, 200, 150, 0.49f), W, H));  // conf
        AttrBox h = car(960, 540, 200, 150);
        h.held = true;
        CHECK(!attr_qualifies(p, h, W, H));                                // predicted box
        CHECK(!attr_qualifies(p, car(105, 540, 200, 150), W, H));          // x1 = 5 <= 9.6 (0.5 % of 1920)
        CHECK(attr_qualifies(p, car(111, 540, 200, 150), W, H));           // x1 = 11
        CHECK(!attr_qualifies(p, car(960, 1000, 200, 150), W, H));         // y2 = 1075 >= 1074.6
        CHECK(!attr_qualifies(p, car(960, 540, 260, 100), W, H));          // aspect 2.6
        CHECK(attr_qualifies(p, car(960, 540, 250, 100), W, H));           // aspect 2.5
        AttrBox z{10, 10, 10, 50, 0.9f, false};
        CHECK(!attr_qualifies(p, z, W, H));
    }
    {   // score: conf x area, halved at the border
        CHECK(attr_score(p, car(960, 540, 200, 100, 0.5f), W, H) == 0.5f * 200 * 100);
        CHECK(attr_score(p, car(100, 540, 200, 100, 0.5f), W, H) == 0.25f * 200 * 100);
        CHECK(attr_score(p, car(960, 540, 200, 100, 0.f), W, H) == 0);
    }
    {   // settled: the car got no closer for 0.3 s -> its best box, sent once
        Run r(p);
        r.offer("t1", car(960, 540, 80, 80), 0, 0);       // not qualifying: a fallback is kept meanwhile
        r.offer("t1", car(960, 540, 120, 100), 100, 1);   // first qualifying box
        r.offer("t1", car(960, 540, 200, 150), 200, 2);   // closer (2.5x): best, last gain
        r.offer("t1", car(960, 540, 150, 120), 300, 3);   // worse: not copied
        r.offer("t1", car(960, 540, 205, 152), 400, 4);   // +4 %: better (copied) but no gain -> settle still 200 + 300
        CHECK(r.made == 4);
        CHECK(r.g.held() == 1);
        r.poll(499);
        CHECK(r.sent.empty());
        r.poll(500);
        CHECK(r.sent.size() == 1 && *r.sent[0].crop == 4 && r.sent[0].try_n == 0 && r.sent[0].key == "t1");
        CHECK(r.g.held() == 0);
        // result pending: no second send, nothing copied
        for (double t = 550; t < 3000; t += 50) { r.offer("t1", car(960, 540, 400, 300), t, 9); r.poll(t); }
        CHECK(r.sent.size() == 1 && r.made == 4);
    }
    {   // full view: an approaching car is sent on its first box >= 224 px, not on the far first qualifying one
        Run r(p);
        float w = 130;
        int tag = 0;
        double t = 0;
        for (; w * 0.75f < 224; w *= 1.15f, t += 50) {
            r.offer("t", car(960, 540, w, w * 0.75f), t, ++tag);
            r.poll(t);
            if (!r.sent.empty()) break;
        }
        CHECK(r.sent.empty());  // every box gained >= 10 %: nothing settled
        r.offer("t", car(960, 540, w, w * 0.75f), t, 99);  // short side >= 224
        r.poll(t);
        CHECK(r.sent.size() == 1 && *r.sent[0].crop == 99);
    }
    {   // max wait: a car still slowly getting closer is sent 1.5 s after its first qualifying box
        AttrPolicy big = p;
        big.good_px = 10000;
        Run r(big);
        float w = 130;
        for (double t = 0; t <= 1500; t += 100, w *= 1.06f) {  // area +12 % per 100 ms: always gaining
            r.offer("t", car(960, 540, w, w * 0.75f), t, int(t));
            r.poll(t);
            CHECK(r.sent.size() == (t < 1500 ? 0u : 1u));
        }
        CHECK(*r.sent[0].crop == 1500);
    }
    {   // once: a confident result ends the track's attributes
        Run r(p);
        r.offer("t", car(960, 540, 200, 150), 0, 1);
        r.poll(500);
        CHECK(r.sent.size() == 1);
        r.sent[0].res->conf = 0.9f;
        for (double t = 550; t < 10000; t += 50) { r.offer("t", car(960, 540, 600, 400), t, 2); r.poll(t); }
        CHECK(r.sent.size() == 1 && r.made == 1);
        r.poll(12100);  // ended: no fallback either
        CHECK(r.sent.size() == 1);
    }
    {   // retry: weak result, a box >= 1.3x the area, >= 1 s after the sent one; at most 2 tries
        Run r(p);
        r.offer("t", car(960, 540, 200, 100), 0, 1);  // area 20000
        r.poll(500);
        CHECK(r.sent.size() == 1);
        r.sent[0].res->conf = 0.4f;
        r.offer("t", car(960, 540, 240, 125), 800, 2);   // 1.5x but only 0.8 s later
        r.offer("t", car(960, 540, 250, 100), 1100, 3);  // 1.25x
        r.offer("t", car(960, 540, 200, 200), 1200, 4);  // 2x, 1.2 s later: the retry collects
        r.offer("t", car(960, 540, 225, 200), 1400, 5);  // better (+12.5 %): settles at 1700
        r.offer("t", car(960, 540, 250, 100), 1500, 6);  // only 1.25x the sent one: ignored
        r.poll(1699);
        CHECK(r.sent.size() == 1);
        r.poll(1700);
        CHECK(r.sent.size() == 2 && *r.sent[1].crop == 5 && r.sent[1].try_n == 1);
        r.sent[1].res->conf = 0.3f;  // weak again: no third try
        for (double t = 1750; t < 8000; t += 50) { r.offer("t", car(960, 540, 900, 600), t, 7); r.poll(t); }
        CHECK(r.sent.size() == 2);
    }
    {   // a dropped first crop (conf 0) may be retried; max_tries 1 = never
        Run r(p);
        r.offer("t", car(960, 540, 200, 100), 0, 1);
        r.poll(500);
        r.sent[0].res->conf = 0.f;
        r.offer("t", car(960, 540, 240, 125), 1100, 2);
        r.poll(1600);
        CHECK(r.sent.size() == 2);
        AttrPolicy one = p;
        one.max_tries = 1;
        Run q(one);
        q.offer("t", car(960, 540, 200, 100), 0, 1);
        q.poll(500);
        q.sent[0].res->conf = 0.f;
        q.offer("t", car(960, 540, 240, 125), 1100, 2);
        q.poll(1600);
        CHECK(q.sent.size() == 1);
    }
    {   // end of track: never qualified -> the best fallback >= 64 px, 2 s after the last detection
        Run r(p);
        r.offer("a", car(960, 540, 90, 70), 0, 1);           // short 70
        r.offer("a", car(960, 540, 90, 80, 0.4f), 100, 2);   // low conf, larger: score 0.4*7200 = 2880 < 0.8*6300
        r.offer("a", car(60, 540, 160, 100), 200, 3);        // at the border: 0.8*16000*0.5 = 6400 > 5040 -> best
        r.offer("b", car(960, 300, 60, 50), 0, 4);           // too small for a fallback
        CHECK(r.made == 2);
        r.poll(2199);
        CHECK(r.sent.empty());
        r.poll(2200);
        CHECK(r.sent.size() == 1 && *r.sent[0].crop == 3 && r.sent[0].key == "a" && r.sent[0].try_n == 0);
        CHECK(r.g.held() == 0);
        r.offer("a", car(960, 540, 300, 200), 2300, 5);  // the same id again after its end: done, no new try
        r.poll(5000);
        CHECK(r.sent.size() == 1);
    }
    {   // a track that ends while its view is being collected still sends its best qualifying box
        AttrPolicy lw = p;
        lw.settle_ms = lw.max_wait_ms = 5000;
        Run r(lw);
        r.offer("t", car(960, 540, 200, 150), 0, 1);
        r.poll(1999);
        CHECK(r.sent.empty());
        r.poll(2000);
        CHECK(r.sent.size() == 1 && *r.sent[0].crop == 1);
    }
    {   // bounds: global cap of held crops (fallbacks: half), shared counter, pruning, destructor
        AttrPolicy c = p;
        c.max_held = 4;
        std::atomic<int> held{0};
        {
            Run r(c, &held);
            Run r2(c, &held);  // another camera sharing the cap
            for (int i = 0; i < 3; ++i) r.offer("q" + std::to_string(i), car(960, 540, 200, 150), 0, i);
            for (int i = 0; i < 3; ++i) r2.offer("q" + std::to_string(i), car(960, 540, 200, 150), 0, 10 + i);
            CHECK(held == 4);
            CHECK(r.g.held() + r2.g.held() == 4);
            // full: a better box of a track already holding a crop still replaces it (count unchanged)
            r.offer("q0", car(960, 540, 300, 200), 100, 20);
            CHECK(held == 4);
            r.poll(500);
            r2.poll(500);
            CHECK(held == 0);
            CHECK(r.sent.size() + r2.sent.size() == 4);
            // fallbacks only up to max_held / 2
            for (int i = 0; i < 4; ++i) r.offer("f" + std::to_string(i), car(960, 540, 80, 70), 600, 30 + i);
            CHECK(held == 2);
            // a qualifying box replaces a fallback without counting twice
            r.offer("f0", car(960, 540, 200, 150), 700, 40);
            CHECK(held == 2);
            CHECK(r.g.size() == 7);
            r.poll(700 + 30001);  // everything last seen > 30 s ago: pruned
            CHECK(r.g.size() == 0);
            CHECK(r2.g.size() == 3);
            CHECK(held == 0);
            r2.offer("x", car(960, 540, 200, 150), 40000, 50);
            CHECK(held == 1);
        }
        CHECK(held == 0);  // gates gone (camera removed): their crops are released
    }
    {   // make() returning null keeps nothing; the next box tries again
        Run r(p);
        r.g.offer("t", car(960, 540, 200, 150), W, H, 0, [] { return std::shared_ptr<int>(); });
        CHECK(r.g.held() == 0);
        r.poll(500);
        CHECK(r.sent.empty());
        r.offer("t", car(960, 540, 200, 150), 600, 1);
        r.poll(1100);
        CHECK(r.sent.size() == 1);
    }
    if (fails) { std::printf("%d failure(s)\n", fails); return 1; }
    std::printf("attr_gate_test: all checks passed\n");
    return 0;
}
