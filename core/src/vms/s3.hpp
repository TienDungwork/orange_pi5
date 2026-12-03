// S3 PutObject for the Smart VMS snapshot store (MinIO): path-style URL, AWS SigV4 signed here (no OpenSSL / curl
// aws-sigv4 dependency: curl 7.81 does not send x-amz-content-sha256, which MinIO checks).
#pragma once

#include <ctime>
#include <string>
#include <vector>

namespace aibox::vms {

std::string sha256_hex(const std::string& data);
std::string hmac_sha256(const std::string& key, const std::string& data);  // raw 32 bytes
std::string hex(const std::string& raw);

struct S3Config {
    std::string endpoint;  // http://192.168.1.250:18646
    std::string bucket = "vms-captures";
    std::string region = "us-east-1";
    std::string access_key, secret_key;
    double timeout_s = 15.0;
    int max_retries = 3;  // network errors / 5xx, backoff 200, 400, 800 ms
};

// the signed request headers of one PUT (tests: fixed time)
std::vector<std::string> sigv4_put_headers(const S3Config& cfg, const std::string& host, const std::string& path,
                                           const std::string& body, std::time_t now);

// {category}/{YYYY-MM-DD, UTC+7}/camera_{camera_id}/{32 hex}.jpg
std::string object_key(const std::string& category, const std::string& camera_id, std::time_t now);

struct PutResult {
    bool ok = false;
    int status = 0;  // HTTP status, 0 = transport error
    std::string error;
};

class S3Client {
public:
    explicit S3Client(S3Config cfg);
    bool configured() const { return !cfg_.endpoint.empty() && !cfg_.access_key.empty() && !cfg_.secret_key.empty(); }
    // retried on transport errors / 5xx; 4xx (key, rights, clock) is final
    PutResult put(const std::string& key, const std::string& jpeg);

private:
    PutResult put_once(const std::string& key, const std::string& jpeg);
    S3Config cfg_;
    std::string host_;
};

}  // namespace aibox::vms
