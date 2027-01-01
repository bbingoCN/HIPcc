#pragma once
// The CPU's part of the preprocessor: pieces of text that take one core of the GPU too long, because expanding a macro
// is serial work. Everything else waits for the slowest piece. Runs the functions of k_pp_expand_misses on copies of
// what they read. Included by gpu_preprocess.hpp.
#include <sys/mman.h>
#include <atomic>
#include <map>
#include <memory>
#include <thread>

// Copies of whole GPU buffers, made when they are first needed.
struct PpMirror {
    struct Copy { size_t size; std::unique_ptr<char[]> data; };
    std::map<uintptr_t, Copy> copies;
    template <typename T>
    T* get(T* dev) {
        if (!dev) return nullptr;
        hipDeviceptr_t base = nullptr;
        size_t size = 0;
        HIP_CHECK(hipMemGetAddressRange(&base, &size, (hipDeviceptr_t)dev));
        Copy& c = copies[(uintptr_t)base];
        if (!c.data || c.size != size) {
            c.size = size;
            c.data.reset(new char[size + 64u]); // reads of 16 bytes may go past the end
            HIP_CHECK(hipMemcpy(c.data.get(), base, size, hipMemcpyDeviceToHost));
        }
        return (T*)(c.data.get() + ((uintptr_t)dev - (uintptr_t)base));
    }
    void clear() { copies.clear(); }
};

struct PpBigJob {
    PpBig     big;
    PpChunk   chunk;
    PpTuState st;
    uint32_t  more; // chunks after this one that continue its text
};

// Memory of one thread. Only what is touched takes up any.
struct PpHostWorker {
    static constexpr size_t SCRATCH = 0xF0000000u, OUT = 0x7FFFFFF0u, CC = sizeof(PpCallCache) + PP_CCACHE_TEXT_CAP;
    char *scratch = nullptr, *out = nullptr;
    PpCallCache* cc = nullptr;
    static char* reserve(size_t n) {
        void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) { fprintf(stderr, "hip-cc: error: out of memory in the preprocessor\n"); exit(1); }
        return (char*)p;
    }
    void start() { if (!scratch) { scratch = reserve(SCRATCH); out = reserve(OUT); cc = (PpCallCache*)reserve(CC); } }
    // Gives back what a huge piece has taken.
    void trim(uint32_t out_len) {
        constexpr size_t KEEP = 32u << 20;
        madvise(scratch + KEEP, SCRATCH - KEEP, MADV_DONTNEED);
        if (out_len > KEEP) madvise(out + KEEP, OUT - KEEP, MADV_DONTNEED);
    }
};

struct PpHostText {
    std::unique_ptr<char[]> text;
    uint32_t len = 0;
    StChunk  info{};
    std::vector<HdrCacheDep> deps;
    bool     cacheable = false, marks = false;
    uint32_t counters = 0;
    int32_t  err = PPE_NONE;
    uint32_t err_line = 0, err_def = 0;
};

// What k_pp_expand_misses does for one chunk.
inline void pp_host_expand(PpHostWorker& w, const GpuVfs& vfs, const PpVfsShared& sh, const uint32_t* gbloom, const PpBigJob& job,
                           const char* in, uint32_t in_len, PpHostText& r) {
    w.start();
    const PpChunk& c = job.chunk;
    // Room for the body of a macro is given out before its size is known. A little is enough nearly always, and leaves
    // more for deep nesting.
    for (uint32_t room : {1u << 20, 64u << 20}) {
        PpScratch scr{w.scratch, 0, (uint32_t)PpHostWorker::SCRATCH};
        uint32_t cap = 0;
        PpDepLog* log = (PpDepLog*)scr.alloc((uint32_t)sizeof(PpDepLog), cap);
        log->reset();
        PpIterFrame* stk = (PpIterFrame*)scr.alloc(PP_DEEP_STK * (uint32_t)sizeof(PpIterFrame), cap);
        w.cc->seq++;
        w.cc->text_pos = 0u;
        PpOutBuf out{w.out, (uint32_t)PpHostWorker::OUT - 1u, 0, false};
        PpExpCtx ctx{&job.st, &sh, &vfs, job.st.bloom, &scr, log, gbloom, c.file_id, c.epoch};
        ctx.ccache        = w.cc;
        ctx.cc_text       = (char*)(w.cc + 1);
        ctx.root_out_buf  = w.out;
        ctx.inc_level     = (c.flags >> CHK_LEVEL_SHIFT) & 0xFFu;
        ctx.tu            = c.tu_id;
        ctx.counter_base  = job.big.base;
        ctx.counter_marks = !job.big.exact && sh.digit_names;
        ctx.stk_max       = PP_DEEP_STK;
        ctx.sub_base      = room;
        ctx.sub_max       = PpHostWorker::SCRATCH / 4u;
        pp_expand_iter(ctx, c.line_start, in, in_len, out, stk);
        out.putc('\n');
        if (out.overflow) ctx.too_big = true;
        if (!ctx.too_big && !ctx.err && ctx.saw_pragma) pp_rewrite_pragmas_ni(ctx, c.line_start, w.out, out.len);
        r.err = ctx.err ? ctx.err : ctx.too_big ? (int32_t)PPE_TOO_BIG : (int32_t)PPE_NONE;
        r.err_line = ctx.err_line;
        r.err_def  = ctx.err_def;
        const bool again = r.err == PPE_TOO_BIG && room == 1u << 20;
        if (!r.err) {
            r.len = out.len;
            r.text.reset(new char[out.len]);
            memcpy(r.text.get(), w.out, out.len);
            r.info = st_describe(w.out, out.len, out.len);
            r.counters  = ctx.counter_used;
            r.marks     = pp_counters_ok(ctx);
            r.cacheable = !log->overflow && out.len <= 1048576u && !(ctx.counter_used && !r.marks);
            r.deps.resize(log->cnt);
            for (uint32_t k = 0; k < log->cnt; k++) r.deps[k] = {log->hash[k], log->def_id[k], 0u};
        }
        w.trim(out.len);
        if (!again) return;
    }
}

// Like pp_validate_hdr_cache(): do the names that a text depends on mean the same in another file?
inline bool pp_host_same_deps(const PpBigJob& job, const PpVfsShared& sh, const std::vector<HdrCacheDep>& deps) {
    for (const HdrCacheDep& d : deps) {
        uint32_t found = UINT32_MAX;
        for (uint16_t cur = job.st.hash_head[d.hash & (job.st.hash_cap - 1u)]; cur != PP_HASH_EMPTY; cur = job.st.macros[cur].next) {
            const PpMacroVer& v = job.st.macros[cur];
            if (v.def_epoch <= job.chunk.epoch && job.chunk.epoch < v.undef_epoch && sh.defs[v.def_id].name_hash == d.hash) { found = v.def_id; break; }
        }
        if (found != d.def_id) return false;
    }
    return true;
}

__global__ void k_pp_describe_big(const PpBig* d_big, uint32_t n, const PpChunk* d_chunks, const PpTuState* d_states, PpBigJob* d_jobs) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    PpBigJob& j = d_jobs[i];
    j.big   = d_big[i];
    j.chunk = d_chunks[j.big.cid];
    j.st    = d_states[j.chunk.tu_id];
    j.more  = 0u;
    if (j.chunk.flags & CHK_HAS_CONT)
        while ((d_chunks[j.big.cid + 1u + j.more].flags & CHK_CONT_PREV) && d_chunks[j.big.cid + 1u + j.more].tu_id == j.chunk.tu_id) j.more++;
}

// Where the text of a piece is now, and its entry for the header cache.
struct PpBigDone {
    uint32_t     cid, len, slot, counters;
    uint64_t     stage_off;
    uint32_t     tu, marks;
    unsigned long long err; // as PpExpandOut::d_err
    HdrCacheMeta meta;      // out_len is 0 if it isn't cached
};
__global__ void k_pp_store_big(const PpBigDone* d_done, uint32_t n, PpHdrCacheDev hc, PpExpandOut eo, uint32_t* d_len, uint64_t* d_soff) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const PpBigDone& d = d_done[i];
    d_len[d.cid]  = d.len;
    d_soff[d.cid] = d.stage_off;
    if (d.err != ~0ULL) atomicMin(eo.d_err + d.tu, d.err);
    if (d.slot != UINT32_MAX) {
        if (d.meta.out_len) hc.meta[d.slot] = d.meta;
        __threadfence();
        st_release_u32(hc.state + d.slot, d.meta.out_len ? 2u : 3u);
    }
    eo.add_counters(d.cid, d.counters, d.marks != 0u);
}

// Finds the marks of __COUNTER__ in a chunk with all lanes of a warp. `f` gets the position of each, in order.
template <typename F>
__device__ __forceinline__ void pp_each_mark(const char* s, uint32_t len, uint32_t lane, F f) {
    for (uint32_t p = 0; p < len; p += 32u) {
        uint32_t found = __ballot_sync(0xFFFFFFFFu, p + lane < len && (unsigned char)s[p + lane] == PP_CTR_MARK);
        for (; found; found &= found - 1u) f(p + (uint32_t)__ffs(found) - 2u); // the 0 in front
    }
}
__device__ __forceinline__ uint32_t pp_mark_value(const char* s) {
    uint32_t v = 0;
    for (uint32_t k = 2; k < PP_CTR_WIDTH; k++) v = v * 10u + (uint32_t)(s[k] - '0');
    return v;
}
__device__ __forceinline__ uint32_t pp_digits(uint32_t v) { uint32_t n = 1; for (; v >= 10u; v /= 10u) n++; return n; }

struct PpCounterRun {
    const uint32_t* d_ctr;      // chunks with marks
    uint32_t        n;
    const uint32_t* d_before;   // [chunk]: numbers used by the chunks before it, in all files
    const uint32_t* d_tu_off;   // [tu]: its first chunk
    const uint32_t* d_tu_base;  // [tu]: its first number
    const PpChunk*  d_chunks;
    const char     *hcache, *stage;
    uint32_t*       d_len;
    uint64_t*       d_soff;

    __device__ __forceinline__ const char* text(uint32_t cid) const {
        const uint64_t o = d_soff[cid];
        return (uint32_t)(o >> 32) == STAGE_TAG_HCACHE ? hcache + (uint32_t)o : stage + o;
    }
    __device__ __forceinline__ uint32_t base(uint32_t cid) const {
        const uint32_t tu = d_chunks[cid].tu_id;
        return d_tu_base[tu] + d_before[cid] - d_before[d_tu_off[tu]];
    }
};
// How long the texts are with numbers instead of marks, and where each goes.
__global__ __launch_bounds__(64) void k_pp_measure_counters(PpCounterRun r, uint32_t* d_new_len, uint64_t* d_new_off, uint64_t* d_bump) {
    const uint32_t lane = threadIdx.x & 31u, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, warps = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t i = warp; i < r.n; i += warps) {
        const uint32_t cid = r.d_ctr[i], base = r.base(cid), len = r.d_len[cid];
        const char* s = r.text(cid);
        uint32_t n = len;
        pp_each_mark(s, len, lane, [&](uint32_t at) { n = n - PP_CTR_WIDTH + pp_digits(base + pp_mark_value(s + at)); });
        if (lane == 0u) {
            d_new_len[i] = n;
            d_new_off[i] = atomicAdd((unsigned long long*)d_bump, (unsigned long long)(ST_NOTE + ((n + 15u) & ~15u))) + ST_NOTE;
        }
    }
}
__global__ __launch_bounds__(64) void k_pp_write_counters(PpCounterRun r, const uint32_t* d_new_len, const uint64_t* d_new_off, char* d_text) {
    const uint32_t lane = threadIdx.x & 31u, warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, warps = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t i = warp; i < r.n; i += warps) {
        const uint32_t cid = r.d_ctr[i], base = r.base(cid), len = r.d_len[cid];
        const char* s = r.text(cid);
        char* d = d_text + d_new_off[i];
        uint32_t from = 0, to = 0;
        auto copy = [&](uint32_t end) {
            for (uint32_t k = lane; from + k < end; k += 32u) d[to + k] = s[from + k];
            to += end - from;
        };
        pp_each_mark(s, len, lane, [&](uint32_t at) {
            copy(at);
            uint32_t v = base + pp_mark_value(s + at);
            const uint32_t n = pp_digits(v);
            if (lane == 0u) for (uint32_t k = n; k--; v /= 10u) d[to + k] = (char)('0' + v % 10u);
            to += n;
            from = at + PP_CTR_WIDTH;
        });
        copy(len);
        __syncwarp(); // all lanes have read the old place
        if (lane == 0u) { // The numbers only change which texts are the same.
            const StNote old = *(const StNote*)(s - ST_NOTE);
            StNote now{old.key == st_note_key(len) ? st_note_key(d_new_len[i]) : 0u, old.info};
            now.info.hash[0] = st_mix(now.info.hash[0], base + 1u);
            now.info.hash[1] = st_mix(now.info.hash[1], ~(uint64_t)base);
            *(StNote*)(d_text + d_new_off[i] - ST_NOTE) = now;
        }
        if (lane == 0u) { r.d_len[cid] = d_new_len[i]; r.d_soff[cid] = (uint64_t)STAGE_TAG_COUNTED << 32 | d_new_off[i]; }
        __syncwarp();
    }
}

// The numbers that each file uses.
__global__ void k_pp_counters_of_tus(const uint32_t* d_before, const uint32_t* d_tu_off, uint32_t num_tus, uint32_t* d_used) {
    const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < num_tus) d_used[t] = d_before[d_tu_off[t + 1u]] - d_before[d_tu_off[t]];
}

// Fills PpVfsShared::digit_names: the names of all macros with PP_CTR_MARK in place of a number, for each number that is
// in a name or a part of one.
__global__ void k_vfs_digit_names(const VfsMacroDef* d_defs, uint32_t n, const char* d_text, uint32_t* d_names) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const char* s = d_text + d_defs[i].name_off;
    const uint32_t len = d_defs[i].name_len;
    uint64_t before = PP_DIGIT_SEED;
    for (uint32_t k = 0; k < len; k++) {
        for (uint32_t e = k + 1u; k && e <= len && e <= k + 10u && is_digit_ch((unsigned char)s[e - 1u]); e++) {
            uint64_t h = pp_digit_hash(before, PP_CTR_MARK);
            for (uint32_t q = e; q < len; q++) h = pp_digit_hash(h, (unsigned char)s[q]);
            bloom_set_atomic(d_names, PP_DIGIT_MASK, h);
        }
        before = pp_digit_hash(before, (unsigned char)s[k]);
    }
}
__global__ void k_vfs_find_mark_byte(const char* d_data, uint32_t n, uint32_t* d_found) {
    for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        if ((unsigned char)d_data[i] == PP_CTR_MARK) { *d_found = 1u; return; }
}
