// CPU-cached dma-buf from /dev/dma_heap (RK3588): frame pool memory that RGA writes and the MPP JPEG encoder reads
// by fd (no copy), and the CPU reads through its mapping.
// Cache rule: a device wrote it -> begin_cpu_read() before the CPU reads (invalidate); end_cpu() before a device
// writes it again. The CPU never writes frame pixels.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace aibox {

struct DmaBuf {
    int fd = -1;
    uint8_t* p = nullptr;
    size_t size = 0;
    bool cpu = false;  // inside a begin_cpu_read() .. end_cpu() bracket
    ~DmaBuf();
    void begin_cpu_read();
    void end_cpu();
    // nullptr when no heap could be opened / allocation failed (err says why)
    static std::unique_ptr<DmaBuf> alloc(size_t size, std::string& err);
    static bool available();  // a heap opened once (cached answer)
};

}  // namespace aibox
