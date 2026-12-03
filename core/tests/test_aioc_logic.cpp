// The business tests of vehicle-deepstream server_aioc (tests/business_cpp: test_business, test_violation,
// test_lane_rules, test_direction, test_snapshot_pairing case 4) ported to doctest against core/src/aioc.
#include <doctest.h>

#include <algorithm>
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#include "aioc/plate_logic.hpp"
#include "aioc/violation_logic.hpp"

using namespace aibox;
using namespace aibox::aioc;

namespace {

CharSequence makeChars(const std::string& text, double conf = 0.9) {
    CharSequence out;
    for (char c : text) out.push_back(CharReading{std::string(1, c), conf});
    return out;
}

void finalizeTrack(TrackPlateState* st, int n, const std::string& text = "14A12345") {
    st->onEnterPolygon(0.0);
    for (int i = 0; i < n; ++i) st->addOcrReading(makeChars(text), text, 1.0 + i, 0.9, 100.0, 40.0);
}

}  // namespace

TEST_CASE("aioc plate rules") {
    CHECK(isPlateValid("14A12345"));
    CHECK(!isPlateValid(""));
    CHECK(!isPlateValid("???"));
    CHECK(!isPlateValid("01A12345"));  // DIGIT_CAR prefix
    CHECK(!isPlateValid("ZZ1234"));    // letters not in ALPHA_ARMY
    CHECK(isPlateValid("QA1234"));
    CHECK(normalizePlateForEmit("") == kUnknownPlate);
    CHECK(normalizePlateForEmit(kEmptyPlate) == kUnknownPlate);
    CHECK(normalizePlateForEmit("14A12345") == "14A12345");
    CHECK(normalizePlateForEmit("14a1234") == "14A1234");
    CHECK(normalizePlateForEmit("1C980") == "1C980_unk");
    CHECK(shouldEmitPlate("14A12345", 1));
    CHECK(!shouldEmitPlate(kUnknownPlate, 1));
    CHECK(shouldEmitPlate(kUnknownPlate, 2));
    CHECK(!shouldEmitPlate("14A12345", 0));
    CHECK(!shouldEmitPlate("", 1));
    CHECK(!shouldEmitPlate("11_unk", 1));
    CHECK(shouldEmitPlate("", 2));
    CHECK(emitKind("14A12345", true) == 2);
    CHECK(emitKind("14A12345", false) == 1);
    CHECK((emitKind("14A123_unk", false) == 0 && emitKind(kUnknownPlate, false) == 0));
}

TEST_CASE("aioc fuseChars / selectBestPlate") {
    // per position: most votes, then the higher conf sum, then the char seen first
    CHECK(fuseChars({makeChars("14A12345", 0.9), makeChars("14A12346", 0.95), makeChars("14A12345", 0.5)}) == "14A12345");
    CHECK(fuseChars({makeChars("14A12345", 0.9), makeChars("14A12346", 0.95)}) == "14A12346");
    CHECK(fuseChars({makeChars("14A12345", 0.9), makeChars("14A12346", 0.9)}) == "14A12345");
    CHECK_THROWS(fuseChars({makeChars("14A1234"), makeChars("14A12345")}));
    // groups by length: valid first, then the number of reads, then mean conf
    CHECK(selectBestPlate({makeChars("1C980"), makeChars("1C980"), makeChars("1C980"), makeChars("14A12345")},
                          [](const std::string& t) { return isPlateValid(t); }) == "14A12345");
    CHECK(selectBestPlate({makeChars("14A1234"), makeChars("14A12345"), makeChars("14A12345")},
                          [](const std::string& t) { return isPlateValid(t); }) == "14A12345");
    CHECK(selectBestPlate({}, nullptr).empty());
}

TEST_CASE("aioc DedupCache") {
    {
        DedupCache c;
        CHECK(c.tryEmit(1, "14A12345"));
        CHECK(!c.tryEmit(1, "14A12345"));
    }
    {
        DedupCache c;  // two vehicles with the same text are both emitted
        CHECK(c.tryEmit(1, kUnknownPlate));
        CHECK(c.tryEmit(2, kUnknownPlate));
        CHECK(c.tryEmit(3, "14A12345"));
        CHECK(c.tryEmit(4, "14A12345"));
    }
    {
        DedupCache c;
        CHECK(c.tryEmit(6, "14A12345"));
        CHECK(!c.tryEmit(6, "14A12345"));
        c.forget(6, "14A12345");
        CHECK(c.tryEmit(6, "14A12345"));
    }
    {
        DedupCache c(50, 10.0);
        CHECK(c.tryEmit(7, "14A12345", 100.0));
        CHECK(!c.tryEmit(7, "14A12345", 105.0));
        CHECK(c.tryEmit(7, "14A12345", 111.0));
    }
    {
        DedupCache c(2);
        CHECK(c.tryEmit(10, "A"));
        CHECK(c.tryEmit(11, "B"));
        CHECK(c.tryEmit(12, "C"));
        CHECK(c.tryEmit(10, "A"));
    }
}

TEST_CASE("aioc TrackPlateState") {
    {
        TrackPlateState st(1, 0.0, 3);
        CHECK(!st.canOcr());
        CHECK(st.addOcrReading(makeChars("14A12345"), "14A12345", 1.0) == PlateOcrStatus::kRejected);
    }
    {
        TrackPlateState st(2, 0.0, 3);
        st.onEnterPolygon(0.0);
        PlateOcrStatus last = PlateOcrStatus::kRejected;
        for (int i = 0; i < 3; ++i) {
            last = st.addOcrReading(makeChars("14A12345"), "14A12345", 1.0 + i, 0.9, 100.0 + i * 5000.0, 40.0);
            if (i < 2) CHECK(!plateOcrJustFinal(last));
        }
        CHECK(plateOcrJustFinal(last));
        CHECK(st.addOcrReading(makeChars("14A12345"), "14A12345", 4.0, 0.9, 30000.0, 40.0) == PlateOcrStatus::kRejected);
        CHECK(st.hasFinalPlate());
        CHECK(st.plate() == "14A12345");
        CHECK(st.bestSnapshotKey() == "14A12345");
        CHECK(st.plateRecognizeCount() == 3);
    }
    {  // the text with more votes wins over a single sharper read
        TrackPlateState st(3, 0.0, 4);
        st.onEnterPolygon(0.0);
        st.addOcrReading(makeChars("14A99999", 0.99), "14A99999", 1.0, 0.99, 100.0, 40.0);
        for (int i = 0; i < 3; ++i) st.addOcrReading(makeChars("14A12345", 0.80), "14A12345", 2.0 + i, 0.80, 100.0, 40.0);
        CHECK(st.hasFinalPlate());
        CHECK(st.plate() == "14A12345");
    }
    {
        TrackPlateState st(4, 0.0);
        CHECK(st.votedCls() == -1);
        st.addClass(2, 0.9);
        st.addClass(2, 0.8);
        st.addClass(0, 0.95);
        CHECK(st.votedCls() == 2);
    }
    {
        TrackPlateState st(5, 0.0, 20);
        st.onEnterPolygon(0.0);
        st.addOcrReading(makeChars("14A12345"), "14A12345", 1.0, 0.9, 100.0, 40.0);
        CHECK(!st.hasFinalPlate());
        st.onLeavePolygon(2.0);
        CHECK(!st.tryFinalizeMiss(2.5));
        CHECK(st.tryFinalizeMiss(4.0));
        CHECK(st.hasFinalPlate());
    }
    {
        TrackPlateState st(6, 0.0, 20);
        CHECK(!st.shouldForceDelete(1.0));
        CHECK(st.shouldForceDelete(kForceDeleteAgeS + 1.0));
    }
    {  // no reading: never final, unless allow_empty (quirk 2) -> UNKOWN
        TrackPlateState st(7, 0.0, 20);
        st.onEnterPolygon(0.0);
        st.onLeavePolygon(1.0);
        CHECK(!st.tryFinalizeMiss(3.0));
        CHECK(st.tryFinalizeMiss(3.0, true));
        CHECK(st.emitPlate() == kUnknownPlate);
    }
}

TEST_CASE("aioc emit lifecycle") {
    {
        TrackPlateState st(20, 0.0, 2);
        finalizeTrack(&st, 2);
        CHECK(st.hasFinalPlate());
        CHECK(!st.shouldForceDelete(3.0));
        st.markPushed();
        CHECK((st.pushed() && !st.posted()));
        st.unmarkPushed();
        CHECK(!st.pushed());
        st.markPosted();
        CHECK((st.pushed() && st.posted()));
        CHECK(st.shouldForceDelete(3.0));
    }
    {
        TrackPlateState st(21, 0.0, 2);
        finalizeTrack(&st, 2);
        st.onLeavePolygon(3.0);
        CHECK(st.shouldForceDelete(3.0 + kForceDeleteIdleS + 1.0));
        CHECK(st.shouldForceDelete(kForceDeleteAgeS + 1.0));
    }
    {
        TrackPlateState st(22, 0.0, 2);
        finalizeTrack(&st, 2);
        CHECK(st.emitPlate() == normalizePlateForEmit(st.plate()));
    }
}

TEST_CASE("aioc PlateRecognizer collectReady / commit / settle") {
    PlateConfig cfg;
    cfg.max_recognize_times = 3;
    cfg.send_mode = 2;
    PlateRecognizer rec(cfg);
    const uint64_t track = 100;
    rec.observeVehicle(101, 1, 0.9, false, 1.0);
    CHECK(!rec.plateEventPending(101));
    rec.observeVehicle(track, 0, 0.9, true, 1.0);
    CHECK(rec.plateEventPending(track));
    for (int i = 0; i < 3; ++i) rec.addOcrReading(track, makeChars("14A12345"), "14A12345", 1.0 + i, 0.9, 100.0, 40.0);
    CHECK(rec.awaitingSnapshot(track));
    std::vector<ReadyEmit> ready;
    rec.collectReady(5.0, &ready);
    REQUIRE(ready.size() == 1);
    CHECK(ready[0].track_id == track);
    CHECK(ready[0].plate == "14A12345");
    CHECK(rec.commitEmit(track, "14A12345", 5.0));
    CHECK(!rec.commitEmit(track, "14A12345", 5.0));
    rec.collectReady(5.2, &ready);
    CHECK(ready.empty());
    rec.settleEmit(track, false);
    rec.collectReady(5.5, &ready);
    CHECK(ready.empty());  // retry throttled 1 s
    rec.collectReady(6.5, &ready);
    CHECK(ready.size() == 1);
    CHECK(rec.commitEmit(track, "14A12345", 6.5));
    rec.settleEmit(track, true);
    CHECK(!rec.awaitingSnapshot(track));
    CHECK(!rec.plateEventPending(track));
    CHECK(rec.cleanup(7.0) == 1);
    CHECK(!rec.hasTrack(track));
}

TEST_CASE("aioc send_mode 1 blocks _unk for good") {
    PlateConfig cfg;
    cfg.max_recognize_times = 2;
    cfg.send_mode = 1;
    PlateRecognizer rec(cfg);
    rec.observeVehicle(300, 0, 0.9, true, 1.0);
    rec.addOcrReading(300, makeChars("???"), "???", 1.0, 0.9, 100.0, 40.0);
    rec.addOcrReading(300, makeChars("???"), "???", 2.0, 0.9, 100.0, 40.0);
    std::vector<ReadyEmit> ready;
    rec.collectReady(5.0, &ready);
    CHECK(ready.empty());
    CHECK(!rec.awaitingSnapshot(300));
    CHECK(rec.cleanup(5.0) == 1);
}

TEST_CASE("aioc quirk fixes: UNKOWN without reads (send_mode 2), track lost in the zone") {
    PlateConfig cfg;
    PlateRecognizer rec(cfg);
    rec.observeVehicle(1, 1, 0.9, true, 1.0);  // entered, never read, then left
    rec.observeVehicle(1, 1, 0.9, false, 1.5);
    rec.observeVehicle(1, 1, 0.9, false, 2.6);
    std::vector<ReadyEmit> ready;
    rec.collectReady(2.6, &ready);
    REQUIRE(ready.size() == 1);
    CHECK(ready[0].plate == kUnknownPlate);

    PlateRecognizer lost(cfg);  // read twice, then gone while inside the zone
    lost.observeVehicle(2, 1, 0.9, true, 1.0);
    lost.addOcrReading(2, makeChars("14A12345"), "14A12345", 1.0);
    lost.addOcrReading(2, makeChars("14A12345"), "14A12345", 1.1);
    CHECK(lost.finalizeMissed(1.5) == 0);
    CHECK(lost.finalizeMissed(2.2) == 1);
    lost.collectReady(2.2, &ready);
    REQUIRE(ready.size() == 1);
    CHECK(ready[0].plate == "14A12345");

    PlateConfig one;
    one.send_mode = 1;
    PlateRecognizer strict(one);  // send_mode 1: no UNKOWN
    strict.observeVehicle(3, 1, 0.9, true, 1.0);
    strict.observeVehicle(3, 1, 0.9, false, 3.0);
    strict.collectReady(3.0, &ready);
    CHECK(ready.empty());
}

TEST_CASE("aioc decision: early agree, short reads do not vote, provisional plate") {
    PlateConfig cfg;  // early_agree 3, min_plate_chars 5
    PlateRecognizer rec(cfg);
    rec.observeVehicle(1, 2, 0.9, true, 1.0);
    rec.addOcrReading(1, makeChars("14A12345"), "14A12345", 1.0);
    CHECK(rec.track(1)->provisionalPlate() == "14A12345");
    rec.addOcrReading(1, makeChars("14A12346"), "14A12346", 1.1);
    rec.addOcrReading(1, makeChars("14A12345"), "14A12345", 1.2);
    CHECK(!rec.track(1)->hasFinalPlate());
    CHECK(plateOcrJustFinal(rec.addOcrReading(1, makeChars("14A12345"), "14A12345", 1.3)));
    CHECK(rec.track(1)->plate() == "14A12345");
    CHECK(rec.track(1)->provisionalPlate().empty());
    CHECK(!rec.canOcr(1));  // still in the zone, no more reads
    std::vector<ReadyEmit> ready;
    rec.collectReady(1.3, &ready);
    REQUIRE(ready.size() == 1);
    CHECK(ready[0].plate == "14A12345");

    // invalid texts never decide early; only short reads -> UNKOWN, not "4_unk"
    rec.observeVehicle(2, 2, 0.9, true, 1.0);
    for (int i = 0; i < 4; ++i) rec.addOcrReading(2, makeChars("4"), "4", 1.0 + 0.1 * i);
    CHECK(!rec.track(2)->hasFinalPlate());
    CHECK(rec.track(2)->provisionalPlate().empty());
    rec.observeVehicle(2, 2, 0.9, false, 2.0);
    rec.observeVehicle(2, 2, 0.9, false, 3.1);
    REQUIRE(rec.track(2)->hasFinalPlate());
    CHECK(rec.track(2)->emitPlate() == kUnknownPlate);

    // a long partial read still votes: "1108_unk" style output stays for 5+ chars
    rec.observeVehicle(3, 2, 0.9, true, 1.0);
    rec.addOcrReading(3, makeChars("14A1"), "14A1", 1.0);
    rec.addOcrReading(3, makeChars("14A123"), "14A123", 1.1);
    rec.observeVehicle(3, 2, 0.9, false, 2.0);
    rec.observeVehicle(3, 2, 0.9, false, 3.1);
    CHECK(rec.track(3)->emitPlate() == "14A123_unk");

    PlateConfig ref;  // the reference: no early decision, every read votes
    ref.early_agree = 0;
    ref.min_plate_chars = 0;
    PlateRecognizer r0(ref);
    r0.observeVehicle(4, 2, 0.9, true, 1.0);
    for (int i = 0; i < 5; ++i) r0.addOcrReading(4, makeChars("14A12345"), "14A12345", 1.0 + 0.1 * i);
    CHECK(!r0.track(4)->hasFinalPlate());
    r0.observeVehicle(5, 2, 0.9, true, 1.0);
    r0.addOcrReading(5, makeChars("4"), "4", 1.0);
    r0.observeVehicle(5, 2, 0.9, false, 2.0);
    r0.observeVehicle(5, 2, 0.9, false, 3.1);
    CHECK(r0.track(5)->emitPlate() == "4_unk");
}

TEST_CASE("aioc snapshot pairing case 4: the fused plate was never read verbatim") {
    TrackPlateState st(13, 0.0, 9);
    st.onEnterPolygon(0.0);
    const char* reads[] = {"14A12341", "14A12341", "14A12341", "14A12341", "14B12349",
                           "14B12349", "14B12349", "14C12349", "14C12349"};
    for (int i = 0; i < 9; ++i)
        st.addOcrReading(makeChars(reads[i]), reads[i], 0.1 * (i + 1), 0.9, 10000.0 + i * 5000.0, 500.0);
    if (!st.hasFinalPlate()) {
        st.onLeavePolygon(2.0);
        st.tryFinalizeMiss(5.0);
    }
    REQUIRE(st.hasFinalPlate());
    CHECK(st.plate() == "14A12349");
    for (const char* r : reads) CHECK(st.plate() != r);
    CHECK(st.bestSnapshotKey() != st.plate());
}

// ------------------------------------------------------------------ violations
namespace {

ViolationPolicy allowBoth() {
    ViolationPolicy p;
    p.set({kNoHelmet, kOverloadPassenger});
    return p;
}

HeadDet head(double cx, double cy, double size, size_t src, bool certain = true) {
    HeadDet h;
    h.box = Box{cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2};
    h.conf = 0.9;
    h.certain = certain;
    h.sources = {src};
    return h;
}

RiderCount countIn(std::vector<HeadDet> heads, const std::vector<Box>& vehicles, size_t v = 0) {
    dedupHeads(&heads);
    std::vector<int> owner;
    assignHeads(heads, vehicles, &owner);
    return countRiders(heads, owner, v, vehicleOverlapped(vehicles, v), vehicles[v]);
}

void voteAll(RiderVote* vote, std::initializer_list<int> counts, bool no_helmet = false) {
    double h = 400.0;
    for (int c : counts) vote->add(RiderCount{c, true}, no_helmet, h--);
}

constexpr double kW = 2560.0, kH = 1440.0;
Box bike(double h, double top = 300.0) { return Box{1000.0, top, 1200.0, top + h}; }

void driveAway(ViolationTracker* tracker, uint64_t id, int zone_from, std::vector<double>* sampled) {
    for (int i = 0; i < 3; ++i) tracker->observe(id, kClassMotorbike, 0.9, 0.0);
    for (int f = 0; f < 20; ++f) {
        const double t = 1.0 + 0.04 * f;
        const double h = 420.0 - 6.0 * f;
        tracker->observe(id, kClassMotorbike, 0.9, t);
        if (tracker->nearSample(id, bike(h), f >= zone_from, kW, kH, t)) sampled->push_back(h);
    }
}

bool hasCode(const std::vector<ViolationUpdate>& out, const char* code) {
    return std::any_of(out.begin(), out.end(), [code](const ViolationUpdate& u) {
        return std::find(u.codes.begin(), u.codes.end(), code) != u.codes.end();
    });
}

}  // namespace

TEST_CASE("aioc rider cluster") {
    const std::vector<Box> moto{{100, 100, 200, 300}};
    RiderCount c = countIn({head(150, 160, 20, 0), head(140, 175, 20, 0), head(160, 190, 20, 0)}, moto);
    CHECK((c.people == 3 && c.clean));
    c = countIn({head(150, 112, 20, 0), head(140, 170, 20, 0), head(160, 175, 20, 0)}, moto);
    CHECK((c.people == 2 && !c.clean));  // front vehicle's head, apart from the chain
    c = countIn({head(150, 170, 20, 0), head(140, 175, 20, 0), head(150, 280, 20, 0)}, moto);
    CHECK((c.people == 2 && !c.clean));  // rear vehicle's head at the bottom
    c = countIn({head(150, 108, 20, 0), head(140, 170, 20, 0), head(160, 175, 20, 0)}, moto);
    CHECK((c.people == 2 && !c.clean));  // cut by the top edge
    {
        std::vector<HeadDet> hs{head(150, 160, 20, 0), head(140, 175, 20, 0), head(150, 195, 20, 0)};
        hs[2].box = Box{135, 188, 165, 205};
        c = countIn(hs, moto);
    }
    CHECK((c.people == 2 && !c.clean));  // wide box
    c = countIn({head(150, 165, 12, 0), head(140, 175, 20, 0), head(160, 190, 20, 0)}, moto);
    CHECK((c.people == 2 && !c.clean));  // 0.6 x median
    c = countIn({head(150, 150, 8, 0), head(140, 175, 20, 0), head(160, 180, 20, 0)}, moto);
    CHECK((c.people == 2 && !c.clean));
    c = countIn({head(150, 160, 20, 0), head(140, 175, 20, 0), head(160, 190, 20, 0, false)}, moto);
    CHECK((c.people == 3 && !c.clean));  // one unk head
    const std::vector<Box> pack{{100, 100, 200, 300}, {170, 90, 260, 280}};
    c = countIn({head(150, 160, 20, 0), head(140, 175, 20, 0), head(155, 190, 20, 0)}, pack);
    CHECK(!c.clean);
}

TEST_CASE("aioc rider vote (5 largest samples)") {
    RiderVote vote;
    voteAll(&vote, {3, 3, 2, 3, 2});
    CHECK(!vote.decided());
    vote.finish();
    CHECK((vote.decided() && vote.overload() && vote.stableCount() == 3));
    RiderVote two;
    voteAll(&two, {3, 3, 2, 2, 2});
    two.finish();
    CHECK((!two.overload() && two.stableCount() == 2));
    RiderVote tie;
    voteAll(&tie, {3, 3, 2, 2, 1});
    tie.finish();
    CHECK((!tie.overload() && tie.stableCount() == 2));
    RiderVote plurality;
    voteAll(&plurality, {2, 1, 3, 3});
    plurality.finish();
    CHECK((!plurality.overload() && plurality.stableCount() == 2));
    RiderVote keep;
    for (int i = 0; i < 5; ++i) keep.add(RiderCount{2, true}, false, 300.0 + i);
    for (int i = 0; i < 3; ++i) keep.add(RiderCount{3, true}, false, 400.0 + i);
    keep.add(RiderCount{3, true}, false, 100.0);
    keep.finish();
    CHECK(keep.overload());
    RiderVote dirty;
    for (int i = 0; i < 5; ++i) dirty.add(RiderCount{4, false}, false, 400.0);
    dirty.finish();
    CHECK((!dirty.overload() && dirty.stableCount() == 2));
    RiderVote few;
    voteAll(&few, {3, 3});
    few.finish();
    CHECK((few.decided() && !few.overload()));
    RiderVote helmet;
    helmet.add(RiderCount{1, true}, true, 400);
    helmet.add(RiderCount{1, true}, true, 399);
    helmet.add(RiderCount{1, true}, false, 398);
    CHECK(helmet.suspect());
    helmet.add(RiderCount{1, true}, false, 397);
    helmet.add(RiderCount{1, true}, true, 396);
    helmet.finish();
    CHECK(helmet.noHelmet());
    RiderVote black;
    black.add(RiderCount{1, true}, true, 400);
    black.add(RiderCount{1, true}, false, 399);
    black.add(RiderCount{1, true}, true, 398);
    black.add(RiderCount{1, true}, false, 397);
    black.add(RiderCount{1, true}, false, 396);
    black.finish();
    CHECK((black.decided() && !black.noHelmet()));
}

TEST_CASE("aioc near window") {
    const ViolationPolicy policy = allowBoth();
    ViolationTracker tracker(&policy);
    std::vector<double> sampled;
    driveAway(&tracker, 7, 3, &sampled);
    REQUIRE(!sampled.empty());
    CHECK(sampled.front() == 420.0);
    CHECK(std::all_of(sampled.begin(), sampled.end(), [](double h) { return h >= 0.85 * 420.0; }));
    CHECK((sampled.size() >= 3 && sampled.size() <= 5));
    for (double h : sampled) tracker.observeHelmet(7, true, RiderCount{3, true}, h);
    std::vector<ViolationUpdate> out;
    tracker.collect(1.70, &out);
    CHECK(!hasCode(out, kOverloadPassenger));
    CHECK(std::any_of(out.begin(), out.end(), [](const ViolationUpdate& u) { return u.want_shot; }));
    out.clear();
    // reference: 2.00. The window closes at t 1.68 or 1.72 depending on how 1.0 + 0.04 * f rounds (aarch64 GCC fuses
    // it into an FMA at -O3); 2.05 is past the 0.3 s settle either way
    tracker.collect(2.05, &out);
    CHECK((hasCode(out, kOverloadPassenger) && hasCode(out, kNoHelmet)));

    ViolationTracker edge(&policy);
    for (int i = 0; i < 3; ++i) edge.observe(9, kClassMotorbike, 0.9, 1.0);
    CHECK(!edge.nearSample(9, Box{1000.0, 1000.0, 1200.0, kH}, true, kW, kH, 1.0));
    CHECK(!edge.nearSample(9, bike(250.0), true, kW, kH, 1.1));
}

TEST_CASE("aioc helmet codes only for bikes that entered the PLATE zone") {
    const ViolationPolicy policy = allowBoth();
    ViolationTracker tracker(&policy);
    std::vector<double> sampled;
    driveAway(&tracker, 11, 100, &sampled);
    for (double h : sampled) tracker.observeHelmet(11, false, RiderCount{3, true}, h);
    std::vector<ViolationUpdate> out;
    tracker.observe(11, kClassMotorbike, 0.9, 2.2);
    tracker.collect(2.25, &out);
    CHECK(!hasCode(out, kOverloadPassenger));
    out.clear();
    tracker.nearSample(11, bike(250.0, 600.0), true, kW, kH, 2.3);
    tracker.collect(2.35, &out);
    CHECK(hasCode(out, kOverloadPassenger));
}

TEST_CASE("aioc engine samples: onSample / onWindowClosed drive the vote") {
    const ViolationPolicy policy = allowBoth();
    ViolationTracker tracker(&policy);
    for (int i = 0; i < 3; ++i) tracker.observe(5, kClassMotorbike, 0.9, 1.0 + 0.05 * i);
    tracker.markZone(5, true);
    for (int i = 0; i < 4; ++i) {
        tracker.onSample(5, 1.2 + 0.1 * i);
        tracker.observeHelmet(5, true, RiderCount{1, true}, 400.0 - i);
    }
    tracker.observe(5, kClassMotorbike, 0.9, 1.6);
    tracker.onWindowClosed(5, 1.6);
    std::vector<ViolationUpdate> out;
    tracker.collect(1.7, &out);
    CHECK(!hasCode(out, kNoHelmet));
    tracker.observe(5, kClassMotorbike, 0.9, 1.9);
    tracker.collect(1.95, &out);
    CHECK(hasCode(out, kNoHelmet));
}

TEST_CASE("aioc store: evidence, claim once, late, hold, gone") {
    ViolationStore store;
    store.put(5, {}, 1.0, 0.0, 3, true);
    CHECK((store.wantsShot(5) && store.needsEvidence(5)));
    store.put(5, {kOverloadPassenger}, 2.0, 0.0, 3, false);
    CHECK((!store.wantsShot(5) && store.needsEvidence(5)));
    store.put(6, {}, 1.0, 0.0, 2, true);
    store.put(6, {}, 2.0, 0.0, 2, false);
    CHECK(!store.needsEvidence(6));

    ViolationPolicy none;  // no MQTT state in the reference = no codes allowed
    TrackFacts facts;
    facts.vehicle_cls = kClassMotorbike;
    facts.no_helmet = true;
    CHECK(evaluate(none, facts).empty());

    ViolationStore s2;
    s2.put(9, {kNoHelmet}, 10.0, 0.0, 1);
    PlatePayload emit;
    emit.track_id = 9;
    emit.plate = "59A12345";
    const auto first = s2.claimPlate(emit, 11.0);
    const auto second = s2.claimPlate(emit, 12.0);
    CHECK((first.size() == 1 && first[0] == kNoHelmet));
    CHECK(second.empty());
    PlatePayload late;
    CHECK(!s2.claimLate(9, kNoHelmet, &late));
    s2.put(9, {kNoHelmet, kOverloadPassenger}, 13.0, 0.0, 3);
    CHECK(s2.claimLate(9, kOverloadPassenger, &late));
    CHECK((late.plate == "59A12345" && late.rider_count == 3));

    ViolationStore waiting;
    waiting.put(4, {kWrongWay}, 1.0);
    CHECK(waiting.unsentCodes(4) == std::vector<std::string>{kWrongWay});
    CHECK(!waiting.hasSentCode(4));
    PlatePayload bare;
    bare.track_id = 4;
    CHECK(waiting.claimPlate(bare, 2.0).size() == 1);
    CHECK((waiting.unsentCodes(4).empty() && waiting.hasSentCode(4)));

    ViolationStore held;
    held.put(1, {kNoHelmet, kOverloadPassenger}, 10.0, 4.0, 2);
    CHECK(!held.holdReady(1, 13.9));
    held.put(1, {kNoHelmet, kOverloadPassenger}, 13.0, 4.0, 2);
    CHECK(held.holdReady(1, 14.0));
    CHECK(!held.holdReady(1, 13.9));
    held.put(1, {kNoHelmet, kOverloadPassenger}, 12.0, 0.0, 2);
    CHECK(held.holdReady(1, 12.0));

    ViolationStore gone;
    gone.put(7, {kOverloadPassenger}, 1.0, 0.0, 3);
    PlatePayload e7;
    e7.track_id = 7;
    gone.claimPlate(e7, 2.0);
    gone.onTrackGone(7);
    CHECK(gone.unsentCodes(7).empty());
    CHECK(gone.hasSentCode(7));
    gone.put(8, {kNoHelmet}, 1.0);
    gone.onTrackGone(8);
    CHECK(gone.unsentCodes(8).size() == 1);
    PlatePayload plain;
    plain.track_id = 10;
    gone.claimPlate(plain, 2.0);
    gone.onTrackGone(10);
    CHECK(!gone.hasSentCode(10));
}

// ------------------------------------------------------------------ wrong way, direction
namespace {

constexpr double kLW = 1280.0, kLH = 720.0, kFps = 25.0;

LaneState runLane(const LaneGeometry& geo, double seconds, const std::function<Box(double)>& box_at) {
    const LaneRuleConfig cfg;
    LaneState state;
    for (int i = 0; i * (1.0 / kFps) <= seconds; ++i) {
        const double t = 100.0 + i / kFps;
        updateLane(cfg, geo, box_at(t - 100.0), kLW, kLH, t, &state);
    }
    return state;
}

Box boxAt(const Point& bottom) { return {bottom.x - 30.0, bottom.y - 60.0, bottom.x + 30.0, bottom.y}; }

}  // namespace

TEST_CASE("aioc wrong way needs the crossing along the arrow") {
    const auto rev_line = makeDirectionLine("REVERSE_DIRECTION", {0.2, 0.5}, {0.8, 0.5}, Point{0.5, 0.8}, true);
    const LaneGeometry geo = buildLaneGeometry({rev_line}, kLW, kLH);
    REQUIRE(geo.reverse.size() == 1);
    const ReverseLine& rev = geo.reverse[0];
    const Point mid{(rev.line.p1.x + rev.line.p2.x) / 2.0, (rev.line.p1.y + rev.line.p2.y) / 2.0};
    const Point arrow = rev.arrow;
    constexpr double kSpeed = 120.0;
    const auto wrong = [&](double t) {
        return boxAt({mid.x + arrow.x * (-180.0 + kSpeed * t), mid.y + arrow.y * (-180.0 + kSpeed * t)});
    };
    CHECK(runLane(geo, 3.0, wrong).wrong_way);
    const auto legal = [&](double t) {
        return boxAt({mid.x - arrow.x * (-180.0 + kSpeed * t), mid.y - arrow.y * (-180.0 + kSpeed * t)});
    };
    CHECK(!runLane(geo, 3.0, legal).wrong_way);
    const auto beside = [&](double t) { return boxAt({rev.line.p2.x + 50.0, 120.0 + kSpeed * t}); };
    CHECK(!runLane(geo, 3.0, beside).wrong_way);
    const LaneGeometry none = buildLaneGeometry({}, kLW, kLH);
    CHECK(none.reverse.empty());
    CHECK(!runLane(none, 3.0, wrong).wrong_way);
    // a line without an arrow is ignored
    const auto no_arrow = makeDirectionLine("REVERSE_DIRECTION", {0.2, 0.5}, {0.8, 0.5}, std::nullopt, true);
    CHECK(buildLaneGeometry({no_arrow}, kLW, kLH).reverse.empty());
}

TEST_CASE("aioc direction IN/OUT only when a line is crossed along its arrow") {
    const auto in_line = makeDirectionLine("IN", {0.1, 0.5}, {0.9, 0.5}, Point{0.5, 0.8}, true);
    {
        DirectionTracker tracker;
        for (int i = 0; i < 10; ++i) tracker.update(1, {100.0, 200.0 + 20.0 * i}, 1280.0, 720.0, i * 0.1);
        CHECK(tracker.directionOf(1).empty());
    }
    {
        DirectionTracker tracker;
        tracker.setLines({in_line});
        CHECK(tracker.directionOf(1).empty());
        tracker.update(1, {640.0, 300.0}, 1280.0, 720.0, 1.0);
        CHECK(tracker.directionOf(1).empty());
        tracker.update(1, {640.0, 400.0}, 1280.0, 720.0, 1.2);
        CHECK(tracker.directionOf(1) == "IN");
    }
    {
        DirectionTracker tracker;
        tracker.setLines({in_line});
        tracker.update(2, {640.0, 400.0}, 1280.0, 720.0, 1.0);
        tracker.update(2, {640.0, 300.0}, 1280.0, 720.0, 1.2);
        CHECK(tracker.directionOf(2).empty());
    }
    {  // a stale gap or a jump clears the crossing
        DirectionTracker tracker;
        tracker.setLines({in_line});
        tracker.update(3, {640.0, 300.0}, 1280.0, 720.0, 1.0);
        tracker.update(3, {640.0, 400.0}, 1280.0, 720.0, 1.2);
        CHECK(tracker.directionOf(3) == "IN");
        tracker.update(3, {640.0, 410.0}, 1280.0, 720.0, 4.0);
        CHECK(tracker.directionOf(3).empty());
    }
}
