// Layer 2 model decryption into a sealed memfd. Built only when -DAIBOX_ENCRYPTED_MODELS is set (see header).
#ifdef AIBOX_ENCRYPTED_MODELS

#include "model_crypt.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <cstring>
#include <cstdio>
#include <cstdlib>

#include <openssl/evp.h>
#include <openssl/kdf.h>
#include <openssl/core_names.h>

namespace aibox {

// .cixe container layout (identical to docs/security-poc/model.go):
//   "CIXE\x01" | uint32 BE header_len | header JSON | nonce[12] | ciphertext | GCM tag[16]
// The header JSON is authenticated as GCM additional data. K_model = HKDF-SHA256(secret=K_device, salt=nil,
// info="aibox-model:"+model_id). Go's x/crypto hkdf with a nil salt uses HashLen zero bytes, which is what
// OpenSSL HKDF also uses when no salt is supplied — so the two implementations interoperate.

static const unsigned char kMagic[5] = {'C', 'I', 'X', 'E', 0x01};

// Minimal extractor for "model_id":"<value>" out of the (flat, ASCII) header JSON the Go packager writes.
static bool json_model_id(const std::string& hdr, std::string& out) {
    const std::string key = "\"model_id\"";
    size_t k = hdr.find(key);
    if (k == std::string::npos) return false;
    size_t c = hdr.find(':', k + key.size());
    if (c == std::string::npos) return false;
    size_t q1 = hdr.find('"', c + 1);
    if (q1 == std::string::npos) return false;
    size_t q2 = hdr.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out = hdr.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

static bool hkdf_sha256(const std::vector<uint8_t>& secret, const std::string& info, uint8_t out[32]) {
    EVP_KDF* kdf = EVP_KDF_fetch(nullptr, "HKDF", nullptr);
    if (!kdf) return false;
    EVP_KDF_CTX* ctx = EVP_KDF_CTX_new(kdf);
    EVP_KDF_free(kdf);
    if (!ctx) return false;
    char digest[] = "SHA256";
    OSSL_PARAM params[4];
    int p = 0;
    params[p++] = OSSL_PARAM_construct_utf8_string(OSSL_KDF_PARAM_DIGEST, digest, 0);
    params[p++] = OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_KEY,
                      const_cast<uint8_t*>(secret.data()), secret.size());
    params[p++] = OSSL_PARAM_construct_octet_string(OSSL_KDF_PARAM_INFO,
                      const_cast<char*>(info.data()), info.size());
    params[p] = OSSL_PARAM_construct_end();
    int rc = EVP_KDF_derive(ctx, out, 32, params);
    EVP_KDF_CTX_free(ctx);
    return rc > 0;
}

static bool read_file(const std::string& path, std::vector<uint8_t>& buf, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "open " + path + " failed"; return false; }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n < 0) { std::fclose(f); err = "stat " + path + " failed"; return false; }
    buf.resize((size_t)n);
    size_t got = std::fread(buf.data(), 1, (size_t)n, f);
    std::fclose(f);
    if (got != (size_t)n) { err = "read " + path + " short"; return false; }
    return true;
}

int decrypt_cixe_to_memfd(const std::string& cixe_path, const std::vector<uint8_t>& k_device,
                          std::string& fdpath, std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_file(cixe_path, raw, err)) return -1;
    if (raw.size() < sizeof(kMagic) + 4 || std::memcmp(raw.data(), kMagic, sizeof(kMagic)) != 0) {
        err = cixe_path + ": not a .cixe container";
        return -1;
    }
    size_t p = sizeof(kMagic);
    uint32_t hlen = (uint32_t(raw[p]) << 24) | (uint32_t(raw[p + 1]) << 16) |
                    (uint32_t(raw[p + 2]) << 8) | uint32_t(raw[p + 3]);
    p += 4;
    if (p + hlen + 12 + 16 > raw.size()) { err = cixe_path + ": truncated"; return -1; }
    std::string header((const char*)&raw[p], hlen);
    p += hlen;

    std::string model_id;
    if (!json_model_id(header, model_id)) { err = cixe_path + ": no model_id in header"; return -1; }

    uint8_t k_model[32];
    if (!hkdf_sha256(k_device, "aibox-model:" + model_id, k_model)) { err = "HKDF failed"; return -1; }

    const uint8_t* nonce = &raw[p];
    p += 12;
    const uint8_t* ct = &raw[p];
    size_t ct_and_tag = raw.size() - p;
    if (ct_and_tag < 16) { err = cixe_path + ": no tag"; return -1; }
    size_t ct_len = ct_and_tag - 16;
    const uint8_t* tag = ct + ct_len;

    std::vector<uint8_t> plain(ct_len);
    EVP_CIPHER_CTX* c = EVP_CIPHER_CTX_new();
    if (!c) { err = "EVP ctx"; return -1; }
    int len = 0, ok = 0;
    bool good = EVP_DecryptInit_ex(c, EVP_aes_256_gcm(), nullptr, nullptr, nullptr) == 1 &&
                EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_IVLEN, 12, nullptr) == 1 &&
                EVP_DecryptInit_ex(c, nullptr, nullptr, k_model, nonce) == 1 &&
                EVP_DecryptUpdate(c, nullptr, &len, (const uint8_t*)header.data(), (int)header.size()) == 1 &&
                EVP_DecryptUpdate(c, plain.data(), &len, ct, (int)ct_len) == 1;
    if (good) {
        EVP_CIPHER_CTX_ctrl(c, EVP_CTRL_GCM_SET_TAG, 16, const_cast<uint8_t*>(tag));
        ok = EVP_DecryptFinal_ex(c, plain.data() + len, &len);
    }
    EVP_CIPHER_CTX_free(c);
    std::memset(k_model, 0, sizeof(k_model));
    if (!good || ok <= 0) { err = cixe_path + ": decrypt failed (wrong box key or tampered)"; return -1; }

    int fd = memfd_create("aibox-model", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) { err = "memfd_create failed"; return -1; }
    ssize_t w = write(fd, plain.data(), plain.size());
    std::memset(plain.data(), 0, plain.size());
    if (w != (ssize_t)ct_len) { close(fd); err = "memfd write short"; return -1; }
    if (fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) != 0) {
        close(fd);
        err = "memfd seal failed";
        return -1;
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "/proc/self/fd/%d", fd);
    fdpath = buf;
    return fd;
}

static int hexnib(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

int decrypt_cixe_to_memfd_env(const std::string& cixe_path, std::string& fdpath, std::string& err) {
    const char* hex = std::getenv("AIBOX_KDEVICE_HEX");
    if (!hex || std::strlen(hex) != 64) { err = "AIBOX_KDEVICE_HEX unset or not 64 hex chars"; return -1; }
    std::vector<uint8_t> k(32);
    for (int i = 0; i < 32; ++i) {
        int hi = hexnib(hex[2 * i]), lo = hexnib(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) { err = "AIBOX_KDEVICE_HEX not hex"; return -1; }
        k[i] = uint8_t((hi << 4) | lo);
    }
    int fd = decrypt_cixe_to_memfd(cixe_path, k, fdpath, err);
    std::memset(k.data(), 0, k.size());
    return fd;
}

}  // namespace aibox

#endif  // AIBOX_ENCRYPTED_MODELS
