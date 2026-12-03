#include "protocol.hpp"

#include <algorithm>
#include <stdexcept>

namespace aibox {

static double clamp01(double v) { return std::min(1.0, std::max(0.0, v)); }

std::optional<BBox> BBox::from_json(const json& j) {
    if (!j.is_object()) return std::nullopt;
    BBox b;
    b.x = py_float(get_or_null(j, "x")).value_or(0.0);
    b.y = py_float(get_or_null(j, "y")).value_or(0.0);
    b.w = py_float(get_or_null(j, "w")).value_or(0.0);
    b.h = py_float(get_or_null(j, "h")).value_or(0.0);
    return b;
}

Point Obj::ground() const {
    if (raw) {
        const auto& r = *raw;
        return {r[0] + r[2] / 2.0, r[1] + r[3]};
    }
    return foot();
}

Point Obj::anchor() const {
    if (cx && cy) return {*cx, *cy};
    return center();
}

BBox Obj::bbox() const { return {clamp01(x), clamp01(y), clamp01(w), clamp01(h)}; }

BBox Obj::frame_bbox() const {
    if (!raw) return bbox();
    const auto& r = *raw;
    return {clamp01(r[0]), clamp01(r[1]), clamp01(r[2]), clamp01(r[3])};
}

static double f_or(const json& v, double def = 0.0) { return py_float(v).value_or(def); }

static long long int_or_throw(const json& v, const char* what) {
    auto i = py_int(v);
    if (!i) throw std::runtime_error(std::string("bad int for ") + what);
    return *i;
}

Obj parse_obj(const json& o) {
    Obj r;
    r.x = f_or(get_or_null(o, "x"));
    r.y = f_or(get_or_null(o, "y"));
    r.w = f_or(get_or_null(o, "w"));
    r.h = f_or(get_or_null(o, "h"));
    json cls = get_or_null(o, "cls");
    r.cls = py_truthy(cls) ? py_str(cls) : "object";
    r.conf = f_or(get_or_null(o, "conf"));
    const json* tr = get(o, "track");
    r.track = tr ? static_cast<int>(int_or_throw(*tr, "track")) : -1;
    r.held = py_truthy(get_or_null(o, "held"));
    json gd = get_or_null(o, "good");
    if (gd.is_boolean()) r.good = gd.get<bool>();
    json cx = get_or_null(o, "cx"), cy = get_or_null(o, "cy");
    if (!cx.is_null()) r.cx = f_or(cx);
    if (!cy.is_null()) r.cy = f_or(cy);
    json dc = get_or_null(o, "dcls");
    if (dc.is_string() && !dc.get_ref<const std::string&>().empty()) r.dcls = dc.get<std::string>();
    if (!get_or_null(o, "rw").is_null()) {
        for (const char* k : {"rx", "ry", "rw", "rh"})
            if (!get(o, k)) throw std::runtime_error(std::string("missing ") + k);
        r.raw = std::array<double, 4>{f_or(o["rx"]), f_or(o["ry"]), f_or(o["rw"]), f_or(o["rh"])};
    }
    return r;
}

static std::optional<std::string> opt_str(const json& v) {
    if (v.is_null()) return std::nullopt;
    if (v.is_string()) return v.get<std::string>();
    return py_str(v);
}

// nesting depth of a JSON text (outside strings); nlohmann parses iteratively but dump() recurses
static int json_depth(const std::string& s) {
    int depth = 0, max_depth = 0;
    bool in_str = false, esc = false;
    for (char c : s) {
        if (in_str) {
            if (esc)
                esc = false;
            else if (c == '\\')
                esc = true;
            else if (c == '"')
                in_str = false;
            continue;
        }
        if (c == '"')
            in_str = true;
        else if (c == '{' || c == '[')
            max_depth = std::max(max_depth, ++depth);
        else if (c == '}' || c == ']')
            --depth;
    }
    return max_depth;
}

// frame / attribute times: epoch ms in [0, MAX_TS_MS] (keeps every ts difference far from overflow)
static long long ts_or_throw(const json& v, const char* what) {
    long long t = int_or_throw(v, what);
    if (t < 0 || t > MAX_TS_MS) throw std::runtime_error(std::string("timestamp out of range: ") + what);
    return t;
}

std::optional<Message> parse_line(const std::string& line_in) {
    if (line_in.size() > MAX_LINE_BYTES) return std::nullopt;
    std::string line = strip(line_in);
    if (line.empty() || line[0] != '{') return std::nullopt;
    if (json_depth(line) > MAX_DEPTH) return std::nullopt;
    json d = json::parse(line, nullptr, false);
    if (d.is_discarded() || !d.is_object()) return std::nullopt;
    json t = get_or_null(d, "t");
    if (!t.is_string()) return std::nullopt;
    const std::string& type = t.get_ref<const std::string&>();
    if (type == "boxes") {
        Boxes b;
        b.cam = py_str(get_or_null(d, "cam"));
        json ts = get_or_null(d, "ts"), w = get_or_null(d, "w"), h = get_or_null(d, "h");
        b.ts = py_truthy(ts) ? ts_or_throw(ts, "ts") : 0;
        b.w = py_truthy(w) ? static_cast<int>(int_or_throw(w, "w")) : 0;
        b.h = py_truthy(h) ? static_cast<int>(int_or_throw(h, "h")) : 0;
        json objs = get_or_null(d, "objs");
        if (py_truthy(objs) && objs.is_array())
            for (const json& o : objs)
                if (o.is_object()) b.objs.push_back(parse_obj(o));
        return Message{std::move(b)};
    }
    if (type == "attr") {
        Attr a;
        a.cam = py_str(get_or_null(d, "cam"));
        const json* tr = get(d, "track");
        a.track = tr ? static_cast<int>(int_or_throw(*tr, "track")) : -1;
        json kind = get_or_null(d, "kind");
        a.kind = py_truthy(kind) ? py_str(kind) : "";
        json cls = get_or_null(d, "cls");
        if (cls.is_string()) a.cls = cls.get<std::string>();
        json vec = get_or_null(d, "vec");
        if (vec.is_array()) {
            a.vec.reserve(vec.size());
            for (const json& v : vec) a.vec.push_back(to_f32(py_float(v).value_or(0.0)));
        }
        json text = get_or_null(d, "text");
        if (!text.is_null()) a.text = opt_str(text);
        json conf = get_or_null(d, "conf"), q = get_or_null(d, "q"), ts = get_or_null(d, "ts");
        if (!conf.is_null()) a.conf = f_or(conf);
        if (!q.is_null()) a.q = f_or(q);
        if (!ts.is_null()) a.ts = ts_or_throw(ts, "ts");
        json jpg = get_or_null(d, "jpg");
        if (jpg.is_string() && !jpg.get_ref<const std::string&>().empty()) {
            std::string bytes = b64decode(jpg.get_ref<const std::string&>());
            if (!bytes.empty()) a.jpg = std::move(bytes);
        }
        d.erase("vec");
        d.erase("jpg");
        a.raw = std::move(d);
        return Message{std::move(a)};
    }
    if (type == "snap") {
        Snap s;
        s.req = py_str(get_or_null(d, "req"));
        s.ok = py_truthy(get_or_null(d, "ok"));
        s.path = opt_str(get_or_null(d, "path"));
        s.error = opt_str(get_or_null(d, "error"));
        json ts = get_or_null(d, "ts");
        if (ts.is_number() && !ts.is_boolean()) {
            auto tv = py_int(ts);
            if (tv && *tv >= 0 && *tv <= MAX_TS_MS) s.ts = tv;
        }
        return Message{std::move(s)};
    }
    if (type == "camstate") {
        CamState c;
        c.cam = py_str(get_or_null(d, "cam"));
        c.up = py_truthy(get_or_null(d, "up"));
        json r = get_or_null(d, "restarts");
        c.restarts = py_truthy(r) ? static_cast<int>(int_or_throw(r, "restarts")) : 0;
        c.error = opt_str(get_or_null(d, "error"));
        return Message{std::move(c)};
    }
    if (type == "models") {
        ModelsMsg m;
        json loaded = get_or_null(d, "loaded");
        if (loaded.is_array())
            for (const json& v : loaded) m.loaded.push_back(py_str(v));
        json failed = get_or_null(d, "failed");
        if (failed.is_object())
            for (auto it = failed.begin(); it != failed.end(); ++it) m.failed[it.key()] = py_str(it.value());
        return Message{std::move(m)};
    }
    if (type == "stat") {
        d.erase("t");
        return Message{Stat{std::move(d)}};
    }
    if (type == "log") {
        json lv = get_or_null(d, "level"), msg = get_or_null(d, "msg");
        return Message{Log{py_truthy(lv) ? py_str(lv) : "info", py_truthy(msg) ? py_str(msg) : ""}};
    }
    if (type == "embed") {
        EmbedResult e;
        e.req = py_str(get_or_null(d, "req"));
        e.ok = py_truthy(get_or_null(d, "ok"));
        json vec = get_or_null(d, "vec");
        if (vec.is_array()) {
            std::vector<double> v;
            for (const json& x : vec) v.push_back(py_float(x).value_or(0.0));
            e.vec = std::move(v);
        }
        e.error = opt_str(get_or_null(d, "error"));
        return Message{std::move(e)};
    }
    return std::nullopt;
}


}  // namespace aibox
