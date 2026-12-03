#include "dmabuf.hpp"

#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__linux__) && __has_include(<linux/dma-heap.h>) && __has_include(<linux/dma-buf.h>)
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#define AIBOX_DMA_HEAP 1
#endif

namespace aibox {

#ifdef AIBOX_DMA_HEAP

namespace {
// "system" (any physical address: RGA3 / MPP take 64-bit) when this user may open it, else "system-dma32" (below
// 4 GB; the heap Rockchip's udev rule opens to everyone). Both are CPU-cached.
int heap_fd() {
    static std::once_flag once;
    static int fd = -1;
    std::call_once(once, [] {
        for (const char* n : {"/dev/dma_heap/system", "/dev/dma_heap/system-dma32"}) {
            fd = ::open(n, O_RDWR | O_CLOEXEC);
            if (fd >= 0) break;
        }
    });
    return fd;
}

void sync(int fd, uint64_t flags) {
    dma_buf_sync s{};
    s.flags = flags;
    while (ioctl(fd, DMA_BUF_IOCTL_SYNC, &s) < 0 && (errno == EINTR || errno == EAGAIN)) {}
}
}  // namespace

DmaBuf::~DmaBuf() {
    end_cpu();
    if (p) munmap(p, size);
    if (fd >= 0) ::close(fd);
}

void DmaBuf::begin_cpu_read() {
    if (cpu || fd < 0) return;
    sync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    cpu = true;
}

void DmaBuf::end_cpu() {
    if (!cpu || fd < 0) return;
    sync(fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_READ);
    cpu = false;
}

std::unique_ptr<DmaBuf> DmaBuf::alloc(size_t size, std::string& err) {
    const int h = heap_fd();
    if (h < 0) { err = "no /dev/dma_heap/system(-dma32)"; return nullptr; }
    dma_heap_allocation_data a{};
    a.len = size;
    a.fd_flags = O_RDWR | O_CLOEXEC;
    if (ioctl(h, DMA_HEAP_IOCTL_ALLOC, &a) < 0) { err = std::string("dma heap alloc: ") + std::strerror(errno); return nullptr; }
    std::unique_ptr<DmaBuf> b(new DmaBuf());
    b->fd = int(a.fd);
    b->size = size;
    void* m = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, b->fd, 0);
    if (m == MAP_FAILED) { err = std::string("dma-buf mmap: ") + std::strerror(errno); return nullptr; }
    b->p = static_cast<uint8_t*>(m);
    return b;
}

bool DmaBuf::available() { return heap_fd() >= 0; }

#else

DmaBuf::~DmaBuf() {}
void DmaBuf::begin_cpu_read() {}
void DmaBuf::end_cpu() {}
std::unique_ptr<DmaBuf> DmaBuf::alloc(size_t, std::string& err) { err = "no dma-heap"; return nullptr; }
bool DmaBuf::available() { return false; }

#endif

}  // namespace aibox
