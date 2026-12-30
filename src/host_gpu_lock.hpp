#pragma once
// Lets one HIPcc process use the GPU at a time. With `make -j12`, a dozen of them have more queues than
// the hardware has slots. The driver then swaps them in and out, and about one compile in a hundred
// hangs or dies with a memory fault. Taking turns costs nothing: one compile already fills the GPU.
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

class GpuLock {
    int fd = -1;
public:
    // HIP_CC_NO_LOCK=1 goes without. The kernel frees the lock when a process ends, however it ends.
    GpuLock() {
        if (getenv("HIP_CC_NO_LOCK")) return;
        const char* dir = getenv("XDG_RUNTIME_DIR");
        const std::string path = (dir && *dir) ? std::string(dir) + "/hipcc-gpu.lock" : "/tmp/hipcc-gpu-" + std::to_string(getuid()) + ".lock";
        fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd < 0) return; // better a small risk than no compiler
        while (flock(fd, LOCK_EX) != 0 && errno == EINTR) {}
    }
    ~GpuLock() { if (fd >= 0) close(fd); }
    GpuLock(const GpuLock&) = delete;
    GpuLock& operator=(const GpuLock&) = delete;
};
