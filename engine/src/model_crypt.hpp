// Layer 2 (docs/SECURITY_PACKAGING.md) — decrypt an encrypted model container (.cixe) into an anonymous,
// sealed RAM file (memfd) and expose it as /proc/self/fd/N so NOE can load it without the plaintext ever
// touching disk. Confirmed on pi6 2026-10-25: noe_load_graph() loads such a path and yields byte-identical
// IO tensor descriptors to a plain-file load (see docs/security-poc/FINDINGS_memfd.md).
//
// This whole translation unit is compiled ONLY when -DAIBOX_ENCRYPTED_MODELS is set. With the flag off (the
// default, and what the live box ships), nothing here is built and the engine loads plaintext .cix exactly as
// before. .cixe support is therefore strictly additive and reversible.
#pragma once

#ifdef AIBOX_ENCRYPTED_MODELS

#include <cstdint>
#include <string>
#include <vector>

namespace aibox {

// Decrypt cixe_path (CIXE container, AES-256-GCM, K_model = HKDF(K_device, model_id); matches the Go packager
// in docs/security-poc/model.go) into a sealed memfd. On success returns an open fd (>=0) and sets fdpath to
// "/proc/self/fd/<fd>" for noe_load_graph. The caller closes the fd after the load returns (NOE reads the whole
// graph during load, so the fd is not needed afterwards). On failure returns -1 and sets err.
int decrypt_cixe_to_memfd(const std::string& cixe_path, const std::vector<uint8_t>& k_device,
                          std::string& fdpath, std::string& err);

// Convenience wrapper used by the engine: pulls K_device (64 hex chars) from the AIBOX_KDEVICE_HEX environment
// variable, which aiboxd sets in the engine's process environment after unwrapping it from the hardware-bound
// license (docs/security-poc/license.go). Returns -1 and sets err if the variable is missing or malformed.
// Production hardening (noted in FINDINGS): pass the key over an inherited fd rather than the environment, since
// a root user can read /proc/<pid>/environ — Layer 2 raises cost, Layer 6 (OP-TEE) is what defeats on-box root.
int decrypt_cixe_to_memfd_env(const std::string& cixe_path, std::string& fdpath, std::string& err);

}  // namespace aibox

#endif  // AIBOX_ENCRYPTED_MODELS
