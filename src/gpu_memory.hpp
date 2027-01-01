#pragma once
// GPU memory for the compiler, in pieces of large blocks that are taken from HIP once.
//
// hipFree() waits until all threads' work on the GPU has ended, and buffers that grow are freed all the time. With three
// batches at work at once, that was a third of the front end's time. gpu_free() only waits for the calling thread's work.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <vector>

class GpuMemory {
    struct Block { char* base; size_t size; std::map<size_t, size_t> free; }; // free: where, how much
    std::mutex m;
    std::vector<Block> blocks;
    std::map<char*, size_t> used;
    size_t total = 0;

    static constexpr size_t STEP = 4096u, LEAST = 64u << 20, MOST = 256u << 20;

    char* take(size_t n) { // from the smallest gap that is large enough
        Block* best = nullptr; size_t at = 0, room = SIZE_MAX;
        for (Block& b : blocks) for (const auto& [o, s] : b.free) if (s >= n && s < room) { best = &b; at = o; room = s; }
        if (!best) return nullptr;
        best->free.erase(at);
        if (room > n) best->free[at + n] = room - n;
        used[best->base + at] = n;
        return best->base + at;
    }
    void give_back_blocks() { // the ones that nobody uses
        for (size_t i = blocks.size(); i-- > 0;) {
            Block& b = blocks[i];
            if (b.free.size() != 1u || b.free.begin()->second != b.size) continue;
            (void)hipFree(b.base);
            total -= b.size;
            blocks.erase(blocks.begin() + (long)i);
        }
    }

public:
    hipError_t alloc(void** p, size_t n) {
        // Few different sizes, so that what one buffer gives back when it grows fits others
        size_t step = STEP;
        while (step * 16u < n) step *= 2u;
        n = (std::max<size_t>(n, 1u) + step - 1u) / step * step;
        std::lock_guard<std::mutex> lk(m);
        if ((*p = take(n))) return hipSuccess;
        give_back_blocks();
        size_t size = std::max(n, std::clamp(total / 8u / STEP * STEP, LEAST, MOST));
        void* base = nullptr;
        hipError_t e = hipMalloc(&base, size);
        if (e != hipSuccess && size > n) e = hipMalloc(&base, size = n);
        if (e != hipSuccess) return e;
        total += size;
        blocks.push_back({(char*)base, size, {{0u, size}}});
        *p = take(n);
        return hipSuccess;
    }
    hipError_t release(void* ptr) {
        if (!ptr) return hipSuccess;
        const hipError_t e = hipStreamSynchronize(nullptr); // what was launched may still use it
        std::lock_guard<std::mutex> lk(m);
        const auto u = used.find((char*)ptr);
        if (u == used.end()) return hipErrorInvalidValue;
        for (Block& b : blocks) {
            if ((char*)ptr < b.base || (char*)ptr >= b.base + b.size) continue;
            size_t at = (size_t)((char*)ptr - b.base), n = u->second;
            auto next = b.free.lower_bound(at);
            if (next != b.free.end() && at + n == next->first) { n += next->second; next = b.free.erase(next); }
            if (next != b.free.begin()) {
                const auto prev = std::prev(next);
                if (prev->first + prev->second == at) { at = prev->first; n += prev->second; b.free.erase(prev); }
            }
            b.free[at] = n;
            break;
        }
        used.erase(u);
        return e;
    }
    // The start and size of the memory from alloc() that p is in
    std::pair<char*, size_t> around(const void* p) {
        std::lock_guard<std::mutex> lk(m);
        auto u = used.upper_bound((char*)p);
        if (u == used.begin()) return {nullptr, 0};
        --u;
        return *u;
    }
    size_t reserved() { std::lock_guard<std::mutex> lk(m); return total; }
    size_t in_use() {
        std::lock_guard<std::mutex> lk(m);
        size_t n = 0;
        for (const auto& u : used) n += u.second;
        return n;
    }
    void trim() {
        std::lock_guard<std::mutex> lk(m);
        give_back_blocks();
    }
};

inline GpuMemory& gpu_memory() { static GpuMemory* g = new GpuMemory; return *g; } // never deleted: threads may still use it when the process ends

template <typename T> hipError_t gpu_malloc(T** p, size_t bytes) { return gpu_memory().alloc((void**)p, bytes); }
inline hipError_t gpu_free(void* p) { return gpu_memory().release(p); }
