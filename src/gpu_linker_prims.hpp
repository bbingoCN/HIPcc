#pragma once
// Parallel scans and sorts for the linker. They live in a file of their own because
// the library behind them takes most of the build time and they hardly ever change.
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

struct V8 { uint32_t v[8]; }; // eight counters that are summed together

__host__ __device__ inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }

// Placing sections one after the other, each at its own alignment, is a chain of
// functions x -> align_up(x + p, a) + b. That form is closed under composition, so
// a parallel prefix scan can place all of them. `head` starts a new chain.
struct Place { uint64_t p, b; uint32_t a, head; };
struct PlaceThen {
    __host__ __device__ Place operator()(const Place& f, const Place& g) const {
        if (g.head) return g;
        Place r; r.head = f.head;
        uint64_t c = f.b + g.p;
        if (g.a <= f.a) { r.p = f.p; r.a = f.a; r.b = align_up(c, g.a) + g.b; }
        else            { r.p = f.p + align_up(c, f.a); r.a = g.a; r.b = g.b; }
        return r;
    }
};
__host__ __device__ inline uint64_t place_end(const Place& f) { return align_up(f.p, f.a) + f.b; }

// As in CUB: with temp == nullptr these only set temp_bytes. The scans are exclusive.
cudaError_t lk_scan(void* temp, size_t& temp_bytes, uint32_t* from, uint32_t* to, size_t n);
cudaError_t lk_scan(void* temp, size_t& temp_bytes, V8* from, V8* to, size_t n);
cudaError_t lk_scan(void* temp, size_t& temp_bytes, Place* from, Place* to, size_t n);
// Stable sort by key.
cudaError_t lk_sort(void* temp, size_t& temp_bytes, uint32_t* keys, uint32_t* keys_out, uint32_t* vals, uint32_t* vals_out, size_t n);
