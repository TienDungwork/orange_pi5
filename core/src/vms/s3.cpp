#include "vms/s3.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <random>
#include <thread>

#include "api.hpp"

namespace aibox::vms {

static const char* LOGN = "aibox.vms.s3";

// ------------------------------------------------------------------ SHA-256 (FIPS 180-4)
namespace {

constexpr std::array<uint32_t, 64> K = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
    0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
    0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
    0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
    0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
    0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
    0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2};

inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

std::string sha256_raw(const std::string& data) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string msg = data;
    const uint64_t bits = static_cast<uint64_t>(data.size()) * 8;
    msg.push_back(static_cast<char>(0x80));
    while (msg.size() % 64 != 56) msg.push_back('\0');
    for (int i = 7; i >= 0; --i) msg.push_back(static_cast<char>((bits >> (i * 8)) & 0xff));
    uint32_t w[64];
    for (size_t off = 0; off < msg.size(); off += 64) {
        const auto* p = reinterpret_cast<const unsigned char*>(msg.data() + off);
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) | (uint32_t(p[i * 4 + 2]) << 8) |
                   uint32_t(p[i * 4 + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
    }
    std::string out(32, '\0');
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 4; ++j) out[i * 4 + j] = static_cast<char>((h[i] >> (24 - j * 8)) & 0xff);
    return out;
}

std::string utc_fmt(std::time_t t, const char* fmt) {
    std::tm tm{};
    gmtime_r(&t, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, fmt, &tm);
    return buf;
}

std::string key_segment(const std::string& s) {
    std::string out = s;
    for (char& c : out)
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' || c == '_' ||
              c == '-'))
            c = '_';
    return out.empty() ? "unknown" : out;
}

}  // namespace

std::string hex(const std::string& raw) {
    static const char* d = "0123456789abcdef";
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out.push_back(d[c >> 4]);
        out.push_back(d[c & 15]);
    }
    return out;
}

std::string sha256_hex(const std::string& data) { return hex(sha256_raw(data)); }

std::string hmac_sha256(const std::string& key_in, const std::string& data) {
    std::string key = key_in.size() > 64 ? sha256_raw(key_in) : key_in;
    key.resize(64, '\0');
    std::string ipad(64, '\0'), opad(64, '\0');
    for (int i = 0; i < 64; ++i) {
        ipad[i] = static_cast<char>(key[i] ^ 0x36);
        opad[i] = static_cast<char>(key[i] ^ 0x5c);
    }
    return sha256_raw(opad + sha256_raw(ipad + data));
}

// ------------------------------------------------------------------ SigV4
std::vector<std::string> sigv4_put_headers(const S3Config& cfg, const std::string& host, const std::string& path,
                                           const std::string& body, std::time_t now) {
    const std::string amz_date = utc_fmt(now, "%Y%m%dT%H%M%SZ");
    const std::string day = amz_date.substr(0, 8);
    const std::string payload_hash = sha256_hex(body);
    const std::string signed_headers = "content-type;host;x-amz-content-sha256;x-amz-date";
    const std::string canonical = "PUT\n" + path + "\n\n" + "content-type:image/jpeg\n" + "host:" + host + "\n" +
                                  "x-amz-content-sha256:" + payload_hash + "\n" + "x-amz-date:" + amz_date + "\n\n" +
                                  signed_headers + "\n" + payload_hash;
    const std::string scope = day + "/" + cfg.region + "/s3/aws4_request";
    const std::string to_sign = "AWS4-HMAC-SHA256\n" + amz_date + "\n" + scope + "\n" + sha256_hex(canonical);
    std::string k = hmac_sha256("AWS4" + cfg.secret_key, day);
    k = hmac_sha256(k, cfg.region);
    k = hmac_sha256(k, "s3");
    k = hmac_sha256(k, "aws4_request");
    const std::string sig = hex(hmac_sha256(k, to_sign));
    return {"Content-Type: image/jpeg", "x-amz-content-sha256: " + payload_hash, "x-amz-date: " + amz_date,
            "Authorization: AWS4-HMAC-SHA256 Credential=" + cfg.access_key + "/" + scope +
                ", SignedHeaders=" + signed_headers + ", Signature=" + sig,
            "Expect:"};
}

std::string object_key(const std::string& category, const std::string& camera_id, std::time_t now) {
    thread_local std::mt19937_64 rng{std::random_device{}()};
    char id[33];
    std::snprintf(id, sizeof id, "%016llx%016llx", static_cast<unsigned long long>(rng()),
                  static_cast<unsigned long long>(rng()));
    return key_segment(category) + "/" + utc_fmt(now + 7 * 3600, "%Y-%m-%d") + "/camera_" + key_segment(camera_id) +
           "/" + id + ".jpg";
}

// ------------------------------------------------------------------ client
S3Client::S3Client(S3Config cfg) : cfg_(std::move(cfg)) {
    while (!cfg_.endpoint.empty() && cfg_.endpoint.back() == '/') cfg_.endpoint.pop_back();
    const auto scheme = cfg_.endpoint.find("://");
    host_ = scheme == std::string::npos ? cfg_.endpoint : cfg_.endpoint.substr(scheme + 3);
}

PutResult S3Client::put_once(const std::string& key, const std::string& jpeg) {
    const std::string path = "/" + cfg_.bucket + "/" + key;
    PutResult r;
    try {
        HttpResponse resp = http_request("PUT", cfg_.endpoint + path, &jpeg,
                                         sigv4_put_headers(cfg_, host_, path, jpeg, std::time(nullptr)), cfg_.timeout_s);
        r.status = resp.status;
        r.ok = resp.status >= 200 && resp.status < 300;
        if (!r.ok) {
            const auto b = resp.body.find("<Code>"), e = resp.body.find("</Code>");
            r.error = b != std::string::npos && e > b ? resp.body.substr(b + 6, e - b - 6) : resp.body.substr(0, 200);
        }
    } catch (const std::exception& e) {
        r.error = e.what();
    }
    return r;
}

PutResult S3Client::put(const std::string& key, const std::string& jpeg) {
    PutResult r;
    for (int attempt = 0; attempt <= cfg_.max_retries; ++attempt) {
        if (attempt > 0) std::this_thread::sleep_for(std::chrono::milliseconds(200 << (attempt - 1)));
        r = put_once(key, jpeg);
        if (r.ok || (r.status >= 400 && r.status < 500)) break;
    }
    if (!r.ok) LOGW(LOGN, "S3 PUT %s failed: %d %s", key.c_str(), r.status, r.error.c_str());
    return r;
}

}  // namespace aibox::vms
