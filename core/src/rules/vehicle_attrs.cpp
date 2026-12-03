#include "vehicle_attrs.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <map>
#include <set>

#include "base.hpp"

namespace aibox {

bool is_vehicle_class(const std::string& cls) {
    return std::find(VEHICLE_CLASSES.begin(), VEHICLE_CLASSES.end(), cls) != VEHICLE_CLASSES.end();
}

static std::string lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string brand_display(const std::string& raw) {
    // the 30 labels of car_attribute_v1 (engine/src/models/plate.cpp kBrands, the model's own spelling) + the right
    // spellings, by lower case
    static const std::map<std::string, std::string> names = {
        {"audi", "Audi"},
        {"bwm", "BMW"},
        {"bmw", "BMW"},
        {"bentley", "Bentley"},
        {"ferrari", "Ferrari"},
        {"ford", "Ford"},
        {"honda", "Honda"},
        {"hyundai", "Hyundai"},
        {"infiniti", "Infiniti"},
        {"isuzu", "Isuzu"},
        {"kia", "Kia"},
        {"land-rover", "Land Rover"},
        {"land rover", "Land Rover"},
        {"lamorghini", "Lamborghini"},
        {"lamborghini", "Lamborghini"},
        {"lexus", "Lexus"},
        {"mg", "MG"},
        {"madaz", "Mazda"},
        {"mazda", "Mazda"},
        {"maybach", "Maybach"},
        {"mescedes", "Mercedes-Benz"},
        {"mercedes", "Mercedes-Benz"},
        {"mercedes-benz", "Mercedes-Benz"},
        {"mini cooper", "Mini"},
        {"mini", "Mini"},
        {"mitsubishi", "Mitsubishi"},
        {"nissan", "Nissan"},
        {"peugeot", "Peugeot"},
        {"porsche", "Porsche"},
        {"rolls-royce", "Rolls-Royce"},
        {"subaru", "Subaru"},
        {"suzuki", "Suzuki"},
        {"toyota", "Toyota"},
        {"vinfast", "VinFast"},
        {"volkswagen", "Volkswagen"},
        {"volvo", "Volvo"},
        {"chevrolet", "Chevrolet"},
    };
    std::string s = strip(raw);
    auto it = names.find(lower_ascii(s));
    return it == names.end() ? s : it->second;
}

std::optional<int> seat_count(const std::string& seat) {
    int n = 0;
    size_t i = 0;
    while (i < seat.size() && i < 4 && std::isdigit(static_cast<unsigned char>(seat[i]))) {
        n = n * 10 + (seat[i] - '0');
        ++i;
    }
    if (i == 0 || n <= 0) return std::nullopt;
    if (i < seat.size() && seat[i] != '_' && seat[i] != ' ' && seat[i] != '-') return std::nullopt;  // "5x"
    return n;
}

std::string body_type(int seats) {
    if (seats <= 5) return "car";
    if (seats <= 8) return "suv";
    if (seats <= 16) return "van";
    return "bus";
}

// ------------------------------------------------------------------ VehicleAttrs
std::optional<VehicleAttrs> VehicleAttrs::from(const Attr& a) {
    if (a.kind != "vehicle_attr") return std::nullopt;
    auto text = [&](const char* k) {
        json x = get_or_null(a.raw, k);
        return x.is_string() ? strip(x.get<std::string>()) : std::string();
    };
    VehicleAttrs v;
    v.brand_raw = text("brand");
    v.color = lower_ascii(text("color"));
    v.seat = text("seat");
    if (v.brand_raw.empty() && v.color.empty() && v.seat.empty()) return std::nullopt;
    if (!v.brand_raw.empty()) v.brand = brand_display(v.brand_raw);
    v.seats = seat_count(v.seat);
    if (v.seats) v.body = body_type(*v.seats);
    double c = a.conf.value_or(0.0);
    v.conf = std::isfinite(c) ? std::max(0.0, std::min(1.0, c)) : 0.0;
    v.ts = a.ts.value_or(0);
    v.model = text("model");
    return v;
}

json VehicleAttrs::details() const {
    json d = json::object();
    if (!brand.empty()) {
        d["brand"] = brand;
        d["brand_raw"] = brand_raw;
    }
    if (!color.empty()) d["color"] = color;
    if (!seat.empty()) d["seat"] = seat;
    if (seats) d["seats"] = *seats;
    if (!body.empty()) d["body_type"] = body;
    d["attr_conf"] = py_round(conf, 4);
    return d;
}

json VehicleAttrs::box() const {
    json b = json::object();
    if (!brand.empty()) b["brand"] = brand;
    if (!color.empty()) b["color"] = color;
    if (!seat.empty()) b["seat"] = seat;
    return b;
}

// ------------------------------------------------------------------ VehicleAttrStore
TrackKey VehicleAttrStore::root(TrackKey k) const {
    for (size_t guard = 0; guard <= alias_.size(); ++guard) {  // links only point at roots: no cycle; bounded anyway
        const TrackKey* next = alias_.get(k);
        if (!next) return k;
        k = *next;
    }
    return k;
}

void VehicleAttrStore::link(const TrackKey& newer, const TrackKey& older) {
    TrackKey a = root(newer), b = root(older);
    if (a == b) return;
    alias_.set(a, b);
    if (auto va = attrs_.pop(a)) {  // the better of the two
        const VehicleAttrs* vb = attrs_.get(b);
        if (!vb || va->conf > vb->conf) attrs_.set(b, *va);
    }
}

void VehicleAttrStore::on_boxes(long long ts_ms, const std::vector<Obj>& objs) {
    const double now = static_cast<double>(ts_ms) / 1000.0;
    std::set<TrackKey> present;
    for (const Obj& o : objs)
        if (is_vehicle_class(o.cls)) present.insert(o.key());
    for (const Obj& o : objs) {
        if (!is_vehicle_class(o.cls)) continue;
        const TrackKey k = o.key();
        Track* t = tracks_.get(k);
        if (!t) {
            // a new track where a vehicle track was lost moments ago (the tracker re-found it under a new id): the
            // same vehicle, its attributes are not crop-read a second time. First of equally near ones wins.
            if (!o.held) {
                std::optional<TrackKey> best;
                double best_d = 1e9;
                for (const auto& [pk, p] : tracks_) {
                    if (!p.has_box || present.count(pk) || now < p.last || now - p.last > link_s) continue;
                    if ((pk.cls == "motorbike") != (o.cls == "motorbike")) continue;
                    const double ratio = (o.w * o.h) / std::max(1e-9, p.box.w * p.box.h);
                    if (!(0.5 <= ratio && ratio <= 2.0)) continue;
                    const Point a = o.anchor(), b = p.box.anchor();
                    const double d = std::hypot(a.x - b.x, a.y - b.y);
                    if (d <= link_dist * std::max(p.box.w, p.box.h) && d < best_d) {
                        best = pk;
                        best_d = d;
                    }
                }
                if (best) link(k, *best);
            }
            Track fresh;
            fresh.first = now;
            t = &tracks_.set(k, fresh);
        }
        t->last = now;
        if (!o.held || !t->has_box) {  // a held box is the tracker's prediction: the last detection is the link anchor
            t->box = o;
            t->has_box = true;
        }
    }
    gc(now);
}

std::optional<TrackKey> VehicleAttrStore::key_for(const Attr& a) const {
    if (a.cls && !a.cls->empty()) return TrackKey{*a.cls, a.track};
    // attr without cls: the most recently seen track with this id, else a car
    std::optional<TrackKey> best;
    double best_t = 0;
    for (const auto& [k, t] : tracks_) {
        if (k.track != a.track) continue;
        if (!best || t.last > best_t) {
            best = k;
            best_t = t.last;
        }
    }
    if (best) return best;
    return TrackKey{"car", a.track};
}

bool VehicleAttrStore::on_attr(const Attr& a, long long ts_ms) {
    auto v = VehicleAttrs::from(a);
    if (!v) return false;
    auto k = key_for(a);
    if (!k) return false;
    const double now = static_cast<double>(ts_ms) / 1000.0;
    if (Track* t = tracks_.get(*k)) {
        t->last = std::max(t->last, now);
    } else {  // no box of it yet / any more (an attr in flight): kept for gc_s like a track
        Track fresh;
        fresh.first = fresh.last = now;
        tracks_.set(*k, fresh);
    }
    const TrackKey r = root(*k);
    const VehicleAttrs* cur = attrs_.get(r);
    if (cur && cur->conf > v->conf) return false;  // a better try is kept
    if (!v->ts) v->ts = ts_ms;
    attrs_.set(r, *v);
    gc(now);
    return true;
}

const VehicleAttrs* VehicleAttrStore::find(const TrackKey& k) const { return attrs_.get(root(k)); }

bool VehicleAttrStore::pending(const TrackKey& k, long long ts_ms) const {
    const Track* t = tracks_.get(k);
    if (!t || find(k)) return false;
    const double now = static_cast<double>(ts_ms) / 1000.0;
    return now - t->first < pending_s;
}

void VehicleAttrStore::gc(double now) {
    if (last_gc_ && now - *last_gc_ < 1.0 && now >= *last_gc_ && tracks_.size() <= max_tracks) return;
    last_gc_ = now;
    tracks_.erase_if([&](const TrackKey&, const Track& t) { return now - t.last > gc_s || t.last - now > gc_s; });
    while (tracks_.size() > max_tracks) tracks_.erase(tracks_.begin());  // the oldest first
    // every live track points straight at its root (the tracks in between may go), roots of live tracks stay
    std::set<TrackKey> live;
    for (const auto& kv : tracks_) {
        const TrackKey r = root(kv.first);
        live.insert(r);
        if (r != kv.first) alias_.set(kv.first, r);
    }
    alias_.erase_if([&](const TrackKey& k, const TrackKey&) { return !tracks_.contains(k); });
    attrs_.erase_if([&](const TrackKey& r, const VehicleAttrs&) { return !live.count(r); });
}

}  // namespace aibox
