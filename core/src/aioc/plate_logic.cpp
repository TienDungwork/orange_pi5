#include "plate_logic.hpp"

#include <algorithm>
#include <cctype>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace aibox {
namespace aioc {

namespace {

std::string upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

// first two chars: both digits -> not in DIGIT_CAR; both letters -> in ALPHA_ARMY; mixed / short -> ok
bool checkAlphaDigit(std::string_view plate) {
    if (plate.size() < 2) return true;
    const char c0 = static_cast<char>(std::toupper(static_cast<unsigned char>(plate[0])));
    const char c1 = static_cast<char>(std::toupper(static_cast<unsigned char>(plate[1])));
    const std::string prefix{c0, c1};
    if (std::isdigit(static_cast<unsigned char>(c0)) && std::isdigit(static_cast<unsigned char>(c1)))
        return digitCarPrefixes().count(prefix) == 0;
    if (std::isalpha(static_cast<unsigned char>(c0)) && std::isalpha(static_cast<unsigned char>(c1)))
        return alphaArmyPrefixes().count(prefix) != 0;
    return true;
}

bool isBlankPlate(const std::string& plate) { return plate.empty() || plate == kEmptyPlate; }

}  // namespace

int class_id(const std::string& cls) {
    if (cls == "bus") return kClassBus;
    if (cls == "car") return kClassCar;
    if (cls == "motorbike") return kClassMotorbike;
    if (cls == "truck") return kClassTruck;
    return -1;
}

const char* class_name(int cls) {
    switch (cls) {
        case kClassBus: return "bus";
        case kClassCar: return "car";
        case kClassMotorbike: return "motorbike";
        case kClassTruck: return "truck";
        default: return "";
    }
}

const char* vehicle_type_code(int cls) {
    switch (cls) {
        case kClassBus: return "BUS";
        case kClassCar: return "CAR";
        case kClassMotorbike: return "MOTORBIKE";
        case kClassTruck: return "TRUCK";
        default: return nullptr;
    }
}

const std::set<std::string>& digitCarPrefixes() {
    static const std::set<std::string> k = {"00", "01", "02", "03", "04", "05", "06", "07", "08",
                                            "09", "10", "44", "45", "46", "87", "91", "96"};
    return k;
}

const std::set<std::string>& alphaArmyPrefixes() {
    static const std::set<std::string> k = {
        "AA", "AB", "AC", "AD", "AM", "AN", "AT", "AV", "BB", "BC", "BH", "BK", "BL", "BP", "BT", "CA",
        "CB", "CC", "CD", "CH", "CM", "CN", "CP", "CT", "CV", "HA", "HB", "HC", "HD", "HE", "HH", "HN",
        "HQ", "HT", "KA", "KB", "KC", "KD", "KK", "KP", "KT", "KV", "PA", "PG", "PK", "PM", "PQ", "PX",
        "QA", "QB", "QC", "QH", "QM", "TA", "TC", "TH", "TK", "TM", "TN", "TT", "VT"};
    return k;
}

const std::vector<std::string>& defaultPlateStyles() {
    static const std::vector<std::string> k = {"NNCNNNNN", "NNCNNNNNN", "CCNNNN",    "NNCNNNN",   "NNCCNNNN",
                                               "NNNNNCC",  "NNNNNCN",   "NNNNNCCNN", "NNCCNNNNN", "NNCCNNNNNN"};
    return k;
}

bool matchesPlateStyle(std::string_view plate, std::string_view style) {
    if (plate.size() != style.size()) return false;
    for (size_t i = 0; i < plate.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(plate[i]);
        if (style[i] == 'N' && std::isdigit(ch) == 0) return false;
        if (style[i] == 'C' && std::isalpha(ch) == 0) return false;
    }
    return true;
}

bool isPlateValid(const std::string& plate, const std::vector<std::string>& styles) {
    const std::string text = upper(plate);
    if (text.empty()) return false;
    bool matched = false;
    for (const std::string& style : styles)
        if (matchesPlateStyle(text, style)) {
            matched = true;
            break;
        }
    return matched && checkAlphaDigit(text);
}

bool isPlateValid(const std::string& plate) { return isPlateValid(plate, defaultPlateStyles()); }

std::string fuseChars(const std::vector<CharSequence>& readings) {
    if (readings.empty()) return std::string();
    const size_t length = readings.front().size();
    for (const CharSequence& r : readings)
        if (r.size() != length) throw std::invalid_argument("fuseChars requires all readings same length");
    struct CharStat {
        std::string text;
        int votes = 0;
        double total_conf = 0.0;
    };
    std::string fused;
    for (size_t i = 0; i < length; ++i) {
        std::vector<CharStat> stats;  // order of first appearance: a full tie keeps the char seen first
        for (const CharSequence& r : readings) {
            const std::string text = upper(r[i].text);
            auto it = std::find_if(stats.begin(), stats.end(), [&text](const CharStat& s) { return s.text == text; });
            if (it == stats.end())
                stats.push_back({text, 1, r[i].confidence});
            else {
                it->votes += 1;
                it->total_conf += r[i].confidence;
            }
        }
        const CharStat* best = &stats.front();
        for (const CharStat& s : stats)
            if (s.votes > best->votes || (s.votes == best->votes && s.total_conf > best->total_conf)) best = &s;
        fused += best->text;
    }
    return fused;
}

std::string selectBestPlate(const std::vector<CharSequence>& list_plate_chars, const PlateValidator& is_valid) {
    std::vector<std::pair<size_t, std::vector<CharSequence>>> groups;  // by length, in order of first appearance
    for (const CharSequence& chars : list_plate_chars) {
        if (chars.empty()) continue;
        auto it = std::find_if(groups.begin(), groups.end(), [&chars](const auto& g) { return g.first == chars.size(); });
        if (it == groups.end())
            groups.push_back({chars.size(), {chars}});
        else
            it->second.push_back(chars);
    }
    if (groups.empty()) return std::string();
    struct Scored {
        bool valid = false;
        size_t count = 0;
        double mean_conf = 0.0;
        std::string fused;
    };
    std::vector<Scored> scored;
    for (const auto& g : groups) {
        const std::string fused = fuseChars(g.second);
        double total = 0.0;
        size_t n = 0;
        for (const CharSequence& chars : g.second) {
            for (const CharReading& ch : chars) total += ch.confidence;
            n += chars.size();
        }
        scored.push_back({is_valid ? is_valid(fused) : false, g.second.size(), n > 0 ? total / static_cast<double>(n) : 0.0,
                          fused});
    }
    std::stable_sort(scored.begin(), scored.end(), [](const Scored& a, const Scored& b) {
        if (a.valid != b.valid) return a.valid > b.valid;
        if (a.count != b.count) return a.count > b.count;
        return a.mean_conf > b.mean_conf;
    });
    return scored.front().fused;
}

std::string normalizePlateForEmit(const std::string& plate, const std::vector<std::string>& styles) {
    const std::string text = upper(trim(plate));
    if (text.empty() || text == kEmptyPlate) return kUnknownPlate;
    if (!isPlateValid(text, styles)) return text + kUnkSuffix;
    return text;
}

std::string normalizePlateForEmit(const std::string& plate) { return normalizePlateForEmit(plate, defaultPlateStyles()); }

bool shouldEmitPlate(const std::string& plate, int send_mode) {
    if (send_mode == 2) return true;
    if (send_mode == 1) {
        if (plate == kUnknownPlate) return false;
        if (ends_with(plate, kUnkSuffix)) return false;
        return !plate.empty();
    }
    return false;
}

int emitKind(const std::string& plate, bool has_violation) {
    if (has_violation) return 2;
    return shouldEmitPlate(plate, 1) ? 1 : 0;
}

// ------------------------------------------------------------------ TrackPlateState
TrackPlateState::TrackPlateState(uint64_t track_id, double created_at_s, int max_recognize_times,
                                 std::vector<std::string> styles)
    : track_id_(track_id), max_recognize_times_(max_recognize_times), styles_(std::move(styles)),
      created_at_s_(created_at_s), last_seen_s_(created_at_s) {
    if (styles_.empty()) styles_ = defaultPlateStyles();
}

void TrackPlateState::onEnterPolygon(double now_s) {
    in_polygon_ = true;
    ever_entered_polygon_ = true;
    last_in_zone_at_s_ = now_s;
}

void TrackPlateState::onLeavePolygon(double now_s) {
    in_polygon_ = false;
    last_in_zone_at_s_ = now_s;
}

bool TrackPlateState::tryFinalizeMiss(double now_s, bool allow_empty) {
    if (has_final_plate_ || in_polygon_) return false;
    if (idleOutOfZoneS(now_s) <= kMissTrackIdleS) return false;
    return finalizePlate(now_s, allow_empty && ever_entered_polygon_);
}

bool TrackPlateState::canOcr() const {
    return in_polygon_ && !has_final_plate_ && plate_recognize_count_ < max_recognize_times_;
}

void TrackPlateState::pickBestSnapshotKey() {
    if (samples_by_plate_.empty()) {
        best_snapshot_key_.clear();
        return;
    }
    if (!isBlankPlate(plate_)) {
        auto it = samples_by_plate_.find(plate_);
        if (it != samples_by_plate_.end()) {
            best_snapshot_key_ = it->first;
            return;
        }
    }
    auto prefer = [&](const std::string& a, const std::string& b) {
        return snapshotScoreBetter(samples_by_plate_.at(a), samples_by_plate_.at(b));
    };
    std::string best;
    for (const auto& kv : samples_by_plate_) {
        if (isBlankPlate(kv.first)) continue;
        if (best.empty() || prefer(kv.first, best)) best = kv.first;
    }
    if (!best.empty()) {
        best_snapshot_key_ = best;
        return;
    }
    best = samples_by_plate_.begin()->first;
    for (const auto& kv : samples_by_plate_)
        if (prefer(kv.first, best)) best = kv.first;
    best_snapshot_key_ = best;
}

std::string TrackPlateState::decide() const {
    const std::vector<std::string>& styles = styles_;
    const PlateValidator valid = [&styles](const std::string& text) { return isPlateValid(text, styles); };
    if (min_chars_ <= 0) return selectBestPlate(list_plate_chars_, valid);
    std::vector<CharSequence> voting;
    for (const CharSequence& c : list_plate_chars_)
        if (static_cast<int>(c.size()) >= min_chars_) voting.push_back(c);
    return selectBestPlate(voting, valid);  // only short reads: "" -> UNKOWN
}

std::string TrackPlateState::provisionalPlate() const {
    if (has_final_plate_ || list_plate_chars_.empty()) return std::string();
    std::string p = decide();
    return isPlateValid(p, styles_) ? p : std::string();
}

bool TrackPlateState::finalizePlate(double now_s, bool allow_empty, const std::string* agreed) {
    if (has_final_plate_) return false;
    if (list_plate_chars_.empty() && !allow_empty) return false;
    plate_ = agreed ? *agreed : decide();
    has_final_plate_ = true;
    emit_plate_ = normalizePlateForEmit(plate_, styles_);
    if (now_s > 0.0) final_at_s_ = now_s;
    pickBestSnapshotKey();
    return true;
}

PlateOcrStatus TrackPlateState::addOcrReading(const CharSequence& chars, const std::string& raw, double now_s,
                                              double mean_conf, double sample_area, double plate_area) {
    if (!canOcr()) return PlateOcrStatus::kRejected;
    if (chars.empty()) return PlateOcrStatus::kRejected;
    CharSequence up;
    up.reserve(chars.size());
    double conf_sum = 0.0;
    for (const CharReading& ch : chars) {
        up.push_back({upper(ch.text), ch.confidence});
        conf_sum += ch.confidence;
    }
    const std::string plate_key = upper(raw);
    list_plate_chars_.push_back(std::move(up));
    list_plate_number_.push_back(plate_key);
    plate_recognize_count_ += 1;
    if (first_ocr_at_s_ <= 0.0 && now_s > 0.0) first_ocr_at_s_ = now_s;
    SnapshotScore cand;
    cand.mean_conf = mean_conf > 0.0 ? mean_conf : conf_sum / static_cast<double>(chars.size());
    cand.area = std::max(0.0, sample_area);
    bool better_snap = false;
    auto it = samples_by_plate_.find(plate_key);
    if (it == samples_by_plate_.end() || snapshotScoreBetter(cand, it->second)) {
        samples_by_plate_[plate_key] = cand;
        better_snap = true;
    }
    last_crop_cand_.mean_conf = cand.mean_conf;
    last_crop_cand_.plate_area = std::max(0.0, plate_area);
    if (plate_recognize_count_ >= max_recognize_times_ && finalizePlate(now_s))
        return better_snap ? PlateOcrStatus::kFinalizedBestSnapshot : PlateOcrStatus::kFinalized;
    if (early_agree_ > 0) {  // one valid text read early_agree times: final now
        std::string text;
        for (const CharReading& ch : list_plate_chars_.back()) text += ch.text;
        if (isPlateValid(text, styles_)) {
            int same = 0;
            for (const CharSequence& c : list_plate_chars_) {
                std::string t;
                for (const CharReading& ch : c) t += ch.text;
                same += t == text;
            }
            if (same >= early_agree_ && finalizePlate(now_s, false, &text))
                return better_snap ? PlateOcrStatus::kFinalizedBestSnapshot : PlateOcrStatus::kFinalized;
        }
    }
    return better_snap ? PlateOcrStatus::kBestSnapshot : PlateOcrStatus::kRecognized;
}

double TrackPlateState::idleOutOfZoneS(double now_s) const {
    if (in_polygon_) return 0.0;
    return std::max(0.0, now_s - last_in_zone_at_s_);
}

double TrackPlateState::ageS(double now_s) const { return std::max(0.0, now_s - created_at_s_); }

bool TrackPlateState::shouldForceDelete(double now_s) const {
    if (has_final_plate_ && posted_) return true;
    if (!in_polygon_ && idleOutOfZoneS(now_s) > kForceDeleteIdleS) return true;
    if (ageS(now_s) > kForceDeleteAgeS) return true;
    return false;
}

void TrackPlateState::addClass(int cls, double conf) { list_cls_.emplace_back(cls, conf); }

int TrackPlateState::votedCls() const {
    if (list_cls_.empty()) return -1;
    std::vector<std::pair<int, std::pair<int, double>>> stats;  // cls -> (votes, conf sum), order of appearance
    for (const auto& [cls, conf] : list_cls_) {
        auto it = std::find_if(stats.begin(), stats.end(), [c = cls](const auto& kv) { return kv.first == c; });
        if (it == stats.end())
            stats.push_back({cls, {1, conf}});
        else {
            it->second.first += 1;
            it->second.second += conf;
        }
    }
    const auto* best = &stats.front();
    for (const auto& kv : stats)
        if (kv.second.first > best->second.first ||
            (kv.second.first == best->second.first && kv.second.second > best->second.second))
            best = &kv;
    return best->first;
}

// ------------------------------------------------------------------ DedupCache
void DedupCache::evict(double now_s) {
    while (!fifo_.empty()) {
        auto it = seen_.find(fifo_.front());
        if (it == seen_.end()) {  // forgotten
            fifo_.pop_front();
            continue;
        }
        const bool expired = it->second > 0.0 && now_s > 0.0 && now_s >= it->second;
        if (!expired && seen_.size() <= maxlen_) break;
        seen_.erase(it);
        fifo_.pop_front();
    }
}

bool DedupCache::alreadyEmitted(uint64_t track_id, const std::string& plate, double now_s) const {
    auto it = seen_.find({track_id, plate});
    if (it == seen_.end()) return false;
    if (it->second > 0.0 && now_s > 0.0 && now_s >= it->second) return false;
    return true;
}

void DedupCache::remember(uint64_t track_id, const std::string& plate, double now_s) {
    Key key{track_id, plate};
    const double expire_at = (now_s > 0.0 && ttl_s_ > 0.0) ? now_s + ttl_s_ : 0.0;
    auto res = seen_.insert({key, expire_at});
    if (!res.second) {
        res.first->second = expire_at;
        return;
    }
    fifo_.push_back(std::move(key));
    evict(now_s);
}

bool DedupCache::tryEmit(uint64_t track_id, const std::string& plate, double now_s) {
    if (alreadyEmitted(track_id, plate, now_s)) return false;
    remember(track_id, plate, now_s);
    return true;
}

void DedupCache::forget(uint64_t track_id, const std::string& plate) { seen_.erase({track_id, plate}); }

// ------------------------------------------------------------------ PlateRecognizer
PlateRecognizer::PlateRecognizer(const PlateConfig& config) : config_(config) {
    if (config_.plate_style.empty()) config_.plate_style = defaultPlateStyles();
    if (config_.max_recognize_times <= 0) config_.max_recognize_times = kDefaultMaxRecognizeTimes;
}

bool PlateRecognizer::observeVehicle(uint64_t track_id, int cls, double cls_conf, bool in_zone, double now_s) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) {
        if (auto d = done_.find(track_id); d != done_.end()) {
            if (now_s < d->second) return false;  // decided and sent: no second state
            done_.erase(d);
        }
        it = tracks_.emplace(track_id, TrackPlateState(track_id, now_s, config_.max_recognize_times, config_.plate_style))
                 .first;
        it->second.setDecision(config_.early_agree, config_.min_plate_chars);
    }
    TrackPlateState& st = it->second;
    st.setLastSeenS(now_s);
    if (in_zone) {
        st.onEnterPolygon(now_s);
        if (cls >= 0) st.addClass(cls, cls_conf);
        return false;
    }
    if (st.inPolygon()) st.onLeavePolygon(now_s);
    if (!st.everEnteredPolygon()) return false;
    return st.tryFinalizeMiss(now_s, config_.send_mode == 2 && config_.unknown_without_read);
}

PlateOcrStatus PlateRecognizer::addOcrReading(uint64_t track_id, const CharSequence& chars, const std::string& raw,
                                              double now_s, double mean_conf, double sample_area, double plate_area) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return PlateOcrStatus::kRejected;
    return it->second.addOcrReading(chars, raw, now_s, mean_conf, sample_area, plate_area);
}

CropScore PlateRecognizer::lastCropCandidate(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    return it == tracks_.end() ? CropScore{} : it->second.lastCropCandidate();
}

size_t PlateRecognizer::finalizeMissed(double now_s) {
    const bool allow_empty = config_.send_mode == 2 && config_.unknown_without_read;
    size_t n = 0;
    for (auto& [id, st] : tracks_) {
        // quirk 3: a track that vanished while in the zone leaves it at its last observation
        if (config_.finalize_lost_in_zone && st.inPolygon() && !st.hasFinalPlate() &&
            now_s - st.lastSeenS() > kMissTrackIdleS)
            st.onLeavePolygon(st.lastSeenS());
        if (st.everEnteredPolygon() && st.tryFinalizeMiss(now_s, allow_empty)) ++n;
    }
    return n;
}

std::string PlateRecognizer::bestSnapshotKey(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    return it == tracks_.end() ? std::string() : it->second.bestSnapshotKey();
}

bool PlateRecognizer::awaitingSnapshot(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    return it != tracks_.end() && it->second.hasFinalPlate() && !it->second.posted();
}

bool PlateRecognizer::readyLocked(TrackPlateState& state, double now_s) {
    if (!state.hasFinalPlate() || state.pushed() || state.posted()) return false;
    const std::string& plate = state.emitPlate();
    if (!shouldEmitPlate(plate, config_.send_mode)) {  // a permanent decision
        state.markPosted();
        return false;
    }
    if (state.lastAttemptS() > 0.0 && now_s - state.lastAttemptS() < retry_interval_s_) return false;
    if (dedup_.alreadyEmitted(state.trackId(), plate, now_s)) {
        state.markPosted();
        return false;
    }
    state.setLastAttemptS(now_s);
    return true;
}

void PlateRecognizer::collectReady(double now_s, std::vector<ReadyEmit>* out) {
    if (!out) return;
    out->clear();
    for (auto& [id, st] : tracks_) {
        if (!readyLocked(st, now_s)) continue;
        ReadyEmit re;
        re.track_id = id;
        re.plate = st.emitPlate();
        re.snapshot_key = st.bestSnapshotKey();
        re.vehicle_cls = st.votedCls();
        re.created_at_s = st.createdAtS();
        re.first_ocr_at_s = st.firstOcrAtS();
        re.final_at_s = st.finalAtS();
        re.recognize_count = st.plateRecognizeCount();
        out->push_back(std::move(re));
    }
}

bool PlateRecognizer::commitEmit(uint64_t track_id, const std::string& plate, double now_s) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return false;
    if (!dedup_.tryEmit(track_id, plate, now_s)) return false;
    it->second.markPushed();
    return true;
}

void PlateRecognizer::settleEmit(uint64_t track_id, bool done) {
    auto it = tracks_.find(track_id);
    if (it == tracks_.end()) return;
    if (done) {
        it->second.markPosted();
        return;
    }
    it->second.unmarkPushed();
    dedup_.forget(track_id, it->second.emitPlate());
}

size_t PlateRecognizer::cleanup(double now_s) {
    size_t removed = 0;
    for (auto d = done_.begin(); d != done_.end();) d = now_s >= d->second ? done_.erase(d) : std::next(d);
    for (auto it = tracks_.begin(); it != tracks_.end();) {
        if (it->second.shouldForceDelete(now_s)) {
            if (it->second.posted() && done_.size() < 4096) done_[it->first] = now_s + kDedupTtlS;
            it = tracks_.erase(it);
            ++removed;
        } else {
            ++it;
        }
    }
    return removed;
}

bool PlateRecognizer::plateEventPending(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    return it != tracks_.end() && it->second.everEnteredPolygon() && !it->second.posted();
}

const TrackPlateState* PlateRecognizer::track(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    return it == tracks_.end() ? nullptr : &it->second;
}

bool PlateRecognizer::canOcr(uint64_t track_id) const {
    auto it = tracks_.find(track_id);
    return it != tracks_.end() && it->second.canOcr();
}

}  // namespace aioc
}  // namespace aibox
