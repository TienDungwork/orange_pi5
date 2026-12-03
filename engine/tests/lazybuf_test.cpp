// Lazily allocated detector buffers and the frame-pool trim count (lazybuf.hpp).
//   tests/build_fake.sh builds it as build-fake/lazybuf_test (header only, no NPU)
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "lazybuf.hpp"

using namespace aibox;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

struct Buf {  // as OutBuf (models/model.hpp)
    std::vector<int8_t> data;
    std::atomic<int> refs{0};
};

static std::vector<std::unique_ptr<Buf>> slots(int n) {
    std::vector<std::unique_ptr<Buf>> v;
    for (int i = 0; i < n; ++i) v.push_back(std::make_unique<Buf>());
    return v;
}

static size_t with_bytes(const std::vector<std::unique_ptr<Buf>>& v) {
    size_t n = 0;
    for (auto& b : v) n += !b->data.empty();
    return n;
}

int main() {
    const size_t B8 = 2661120;  // head_det B8 640x384 output (pi6 log)
    {  // nothing claimed: nothing allocated (a detector no camera uses)
        auto v = slots(32);
        CHECK(with_bytes(v) == 0, "no bytes before use");
    }
    {  // one batch at a time: always the same slot, one buffer resident
        auto v = slots(32);
        std::atomic<size_t> bytes{0};
        for (int i = 0; i < 1000; ++i) {
            Buf* b = claim_lazy(v, 3, B8, &bytes);
            CHECK(b == v[0].get(), "slot 0 reused (iteration %d)", i);
            CHECK(b && b->data.size() >= B8, "slot sized");
            CHECK(b && b->refs == 3, "refs set to the batch size");
            if (b) b->refs = 0;  // post workers done
        }
        CHECK(with_bytes(v) == 1, "1 slot resident, got %zu", with_bytes(v));
        CHECK(bytes == B8, "bytes counted once: %zu", bytes.load());
    }
    {  // k in flight at once -> exactly k slots resident, a prefix
        auto v = slots(32);
        std::atomic<size_t> bytes{0};
        std::vector<Buf*> held;
        for (int i = 0; i < 4; ++i) held.push_back(claim_lazy(v, 1, B8, &bytes));
        for (auto* b : held) b->refs = 0;
        for (int r = 0; r < 100; ++r) {  // steady state with 2 in flight: no new slot
            Buf* a = claim_lazy(v, 1, B8, &bytes);
            Buf* b = claim_lazy(v, 1, B8, &bytes);
            a->refs = 0;
            b->refs = 0;
        }
        CHECK(with_bytes(v) == 4, "high-water 4 slots, got %zu", with_bytes(v));
        for (int i = 0; i < 4; ++i) CHECK(!v[size_t(i)]->data.empty(), "prefix slot %d has bytes", i);
        CHECK(bytes == 4 * B8, "bytes %zu", bytes.load());
    }
    {  // all busy -> null; a smaller graph never shrinks, a bigger one grows the slot
        auto v = slots(2);
        Buf* a = claim_lazy(v, 1, 1000);
        Buf* b = claim_lazy(v, 1, 1000);
        CHECK(a && b && a != b, "two slots");
        CHECK(claim_lazy(v, 1, 1000) == nullptr, "every slot busy -> null");
        a->refs = 0;
        std::atomic<size_t> bytes{0};
        Buf* c = claim_lazy(v, 1, 500, &bytes);
        CHECK(c == a && c->data.size() == 1000 && bytes == 0, "smaller request keeps the slot as is");
        c->refs = 0;
        c = claim_lazy(v, 1, 4000, &bytes);
        CHECK(c == a && c->data.size() == 4000 && bytes == 3000, "bigger graph grows the slot (+%zu)", bytes.load());
    }
    {  // concurrent claimers (2 NPU threads + post workers releasing): never more slots than in flight at once
        auto v = slots(32);
        std::atomic<size_t> bytes{0};
        std::atomic<int> inflight{0}, peak{0};
        auto worker = [&](int seed) {
            for (int i = 0; i < 20000; ++i) {
                Buf* b = nullptr;
                while (!(b = claim_lazy(v, 1, 4096 + size_t(seed), &bytes))) std::this_thread::yield();
                const int now = ++inflight;
                int p = peak.load();
                while (now > p && !peak.compare_exchange_weak(p, now)) {}
                b->data[0] = int8_t(seed);  // owned: no other thread touches it
                --inflight;
                b->refs = 0;
            }
        };
        std::thread t1(worker, 1), t2(worker, 2), t3(worker, 3);
        t1.join(); t2.join(); t3.join();
        CHECK(with_bytes(v) >= 1 && with_bytes(v) <= 3, "3 claimers -> at most 3 slots resident, got %zu (peak %d)",
              with_bytes(v), peak.load());
    }
    {  // staging
        std::vector<uint8_t> s;
        std::atomic<size_t> bytes{0};
        ensure_bytes(s, 5898240, &bytes);
        ensure_bytes(s, 5898240, &bytes);
        CHECK(s.size() == 5898240 && bytes == 5898240, "staging sized once");
    }
    {  // frame-pool trim
        CHECK(pool_trim_count(8, 6, 2, 1) == 5, "burst 8 -> keep peak 2 + 1: free 5, got %zu", pool_trim_count(8, 6, 2, 1));
        CHECK(pool_trim_count(8, 2, 2, 1) == 2, "only idle frames are freed");
        CHECK(pool_trim_count(4, 1, 3, 3) == 0, "at keep: nothing");
        CHECK(pool_trim_count(8, 8, 0, 0) == 6, "idle camera keeps min 2");
        CHECK(pool_trim_count(8, 5, 7, 2) == 0, "busy previous window keeps them");
        CHECK(pool_trim_count(3, 3, 0, 0, 1, 2) == 1, "min_keep 2");
    }
    {  // frame-pool cap by bytes (--pool-mb 40, queue depth 2)
        const size_t p1080 = 1920u * 1080 * 3, p720 = 1280u * 720 * 3, p1440 = 2560u * 1440 * 3;
        CHECK(pool_max_frames(2, p1080, 40) == 6, "1080p: 6 frames (was 8), got %zu", pool_max_frames(2, p1080, 40));
        CHECK(pool_max_frames(2, p720, 40) == 8, "720p: the frame cap 8, got %zu", pool_max_frames(2, p720, 40));
        CHECK(pool_max_frames(2, p1440, 40) == 5, "1440p: floor depth + 3 = 5, got %zu", pool_max_frames(2, p1440, 40));
        CHECK(pool_max_frames(2, p1080, 0) == 8, "no byte bound");
        CHECK(pool_max_frames(2, 0, 40) == 8, "size unknown yet");
        CHECK(pool_max_frames(0, p1080, 1) == 4, "depth clamps to 1: floor 4");
    }
    std::printf(fails ? "lazybuf_test: %d FAILED\n" : "lazybuf_test: all passed\n", fails);
    return fails ? 1 : 0;
}
