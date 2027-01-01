#include "compiler_api.hpp"
#include "gpu_x86_enc.hpp"
#include "gpu_types.hpp"
#include "gpu_decl_pass.hpp"
#include "gpu_decl_any_order.hpp"
#include "gpu_func_codegen.hpp"
#include "gpu_ir.hpp"
#include "backend_optimize.hpp"
#include "gpu_elf.hpp"
#include "host_asm_emit.hpp"
#include "host_elf_merge.hpp"
#include <hipcub/hipcub.hpp>
#include <chrono>
#include <memory>
#include <atomic>
#include <mutex>
#include <map>
#include <thread>

// One warp per function
__global__ void k_opt_regalloc(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    const char* __restrict__ d_src,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t opt_limit,
    OptTraceRec* __restrict__ d_opt_tr = nullptr)
{
    __shared__ OptWarpSmem s_warps[4];
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    OptWarpSmem& ws  = s_warps[warp_id];
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        opt_regalloc_warp(jid, lane, ws, d_jobs, d_envs, d_src, d_ir_arena, d_meta, opt_limit, d_opt_tr);
    }
}

__global__ void k_lower_x86(
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t* __restrict__ d_ir_to_byte,
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap)
{
    uint32_t lane = threadIdx.x & 31u;
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        lower_x86_warp(jid, lane, d_jobs, d_ir_arena, d_meta, d_ir_to_byte,
                       d_code_arena, d_code_bump, code_arena_cap,
                       d_reloc_arena, d_reloc_bump, reloc_arena_cap);
    }
}

// Fused Raw-Job Compaction + Per-TU Exact-Range `d_sym_map` Init + BFS Root Seeding!
// Eliminates 114MB full-cap hipMemset(d_sym_map), wasted d_sort_keys/vals writes,
// and separate k_reach_seed pass (saving 158MB re-read of d_flat_raw on Linux!).
__global__ void k_compact_and_seed_d(
    const FuncJob* __restrict__ d_raw_jobs,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_jobs_per_tu,
    uint32_t max_syms_tu,
    TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_jobs,
    uint32_t* __restrict__ d_sym_to_job,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;

    const TuEnv& env = d_envs[tu];
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    if (tid == 0u) d_tus[tu].func_start = dst_base;

    // 1. Clear ONLY [0 .. env.num_syms) in this TU's sym_to_job slice (vectorized uint4!)
    uint32_t nsyms = (env.num_syms <= max_syms_tu) ? env.num_syms : max_syms_tu;
    uint32_t* my_s2j = d_sym_to_job + (size_t)tu * max_syms_tu;
    uint32_t n4 = nsyms >> 2;
    uint4* s2j4 = (uint4*)my_s2j;
    uint4 ff4 = make_uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = tid; i < n4; i += 256u) s2j4[i] = ff4;
    for (uint32_t i = (n4 << 2) + tid; i < nsyms; i += 256u) my_s2j[i] = UINT32_MAX;
    __syncthreads();

    // 2. Coalesced uint32 raw FuncJob compaction (100% coalesced 128B transactions!)
    const FuncJob* src = d_raw_jobs + (size_t)tu * max_jobs_per_tu;
    uint32_t total_u32 = cnt * (uint32_t)(sizeof(FuncJob) / sizeof(uint32_t));
    const uint32_t* src_u32 = (const uint32_t*)src;
    uint32_t* dst_u32 = (uint32_t*)(d_flat_jobs + dst_base);
    for (uint32_t w = tid; w < total_u32; w += 256u) dst_u32[w] = src_u32[w];

    // 3. Populate sym_to_job + warp-aggregated BFS root push!
    for (uint32_t base = 0u; base < cnt; base += 256u) {
        uint32_t i = base + tid;
        bool alive = false;
        uint32_t gidx = dst_base + i;
        if (i < cnt) {
            uint32_t sym_id = __ldg(&src[i].sym_id);
            uint32_t fflags = __ldg(&src[i].func_flags);
            if (sym_id < nsyms) my_s2j[sym_id] = gidx;
            alive = ((fflags & 1u) == 0u);
            if (!alive && sym_id < nsyms) {
                alive = (__ldg(&env.syms[sym_id].is_referenced) != 0);
            }
            d_job_alive[gidx] = alive ? 1u : 0u;
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, alive);
        if (mask != 0u) {
            uint32_t wbase = 0u;
            if (lane == 0u) wbase = atomicAdd(d_q_tail, (uint32_t)__popc(mask));
            wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
            if (alive) {
                uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
                d_bfs_queue[wbase + off] = gidx;
            }
        }
    }
}

__global__ void k_extract_tu_toks(
    const TuDesc* __restrict__ d_tus, uint32_t num_tus,
    uint32_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    d_keys[tu] = d_tus[tu].tok_count;
    d_vals[tu] = tu;
}

// Tag all non-synth string offsets in built Multi-PCH TuEnvs with 0x40000000u (pch_src)
// and mark all PCH FuncJobs with FJ_IN_PCH_TS (256u)!
__global__ void k_tag_pch_env_offsets(
    TuEnv* __restrict__ d_pch_envs,
    FuncJob* __restrict__ d_pch_raw_jobs,
    const uint32_t* __restrict__ d_pch_fcnt,
    uint32_t num_pchs,
    uint32_t pch_max_jobs)
{
    uint32_t k = blockIdx.x;
    if (k >= num_pchs) return;
    TuEnv& env = d_pch_envs[k];
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    auto tag = [](uint32_t& off, uint32_t len) {
        if (len > 0 && !(off & 0x80000000u)) off |= 0x40000000u;
    };
    uint32_t ns = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    for (uint32_t i = tid; i < ns; i += bsz) {
        tag(env.syms[i].name_off, env.syms[i].name_len);
        tag(env.syms[i].asm_name_off, env.syms[i].asm_name_len);
        tag(env.syms[i].alias_off, env.syms[i].alias_len);
    }
    uint32_t nf = (env.num_fields <= env.max_fields) ? env.num_fields : env.max_fields;
    for (uint32_t i = tid; i < nf; i += bsz) {
        tag(env.fields[i].name_off, env.fields[i].name_len);
    }
    // `base` of a deferred struct indexes the list it was built from; the files that clone this
    // environment have a list of their own.
    uint32_t nt = (env.num_types <= env.max_types) ? env.num_types : env.max_types;
    for (uint32_t i = tid; i < nt; i += bsz) {
        TypeRec& t = env.types[i];
        if ((t.kind == TY_STRUCT || t.kind == TY_UNION) && t.is_complete) t.base = 0u;
    }
    uint32_t np = (env.num_params <= env.max_params) ? env.num_params : env.max_params;
    for (uint32_t i = tid; i < np; i += bsz) {
        tag(env.params[i].name_off, env.params[i].name_len);
    }
    uint32_t nc = (env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : env.max_custom_secs;
    for (uint32_t i = tid; i < nc; i += bsz) {
        tag(env.custom_secs[i].name_off, env.custom_secs[i].name_len);
    }
    uint32_t nj = d_pch_fcnt[k];
    FuncJob* jobs = d_pch_raw_jobs + (size_t)k * pch_max_jobs;
    for (uint32_t i = tid; i < nj; i += bsz) {
        jobs[i].func_flags |= 256u; // FJ_IN_PCH_TS
    }
}

// Alignment-safe vectorized 128-bit block zeroing for [byte_off, byte_end)
static __device__ __forceinline__ void block_zero_bytes(
    void* ptr, size_t byte_off, size_t byte_end, uint32_t tid, uint32_t bsz)
{
    if (byte_off >= byte_end) return;
    uint8_t* base = (uint8_t*)ptr;
    uintptr_t p0 = (uintptr_t)(base + byte_off);
    uintptr_t p1 = (uintptr_t)(base + byte_end);
    uintptr_t a0 = (p0 + 15u) & ~uintptr_t(15u);
    uintptr_t a1 = p1 & ~uintptr_t(15u);
    if (a0 < a1) {
        for (uintptr_t p = p0 + tid; p < a0; p += bsz) *(uint8_t*)p = 0u;
        uint4* v4 = (uint4*)a0;
        size_t n4 = (a1 - a0) >> 4;
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = tid; i < n4; i += bsz) v4[i] = z4;
        for (uintptr_t p = a1 + tid; p < p1; p += bsz) *(uint8_t*)p = 0u;
    } else {
        for (uintptr_t p = p0 + tid; p < p1; p += bsz) *(uint8_t*)p = 0u;
    }
}

// Coalesced 250+ GB/s Multi-PCH TuEnv + raw FuncJob clone + exact-tail zeroing (1 block per TU!)
// Also initializes non-PCH TUs (pid < 0) so ZERO pre-Decl giant hipMemsets are needed!
__global__ void k_clone_pch_envs(
    const TuEnv* __restrict__ d_pch_envs,
    const FuncJob* __restrict__ d_pch_raw_jobs,
    const uint32_t* __restrict__ d_pch_fcnt,
    uint32_t pch_max_jobs,
    const int8_t* __restrict__ d_tu_pch_id,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t* __restrict__ d_tu_func_counts,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    int8_t pid = d_tu_pch_id[tu];
    TuEnv& dst = d_envs[tu];
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    uint32_t h4 = TU_SYM_HASH_CAP >> 2;
    uint4* shd = (uint4*)dst.sym_hash;
    uint4* thd = (uint4*)dst.tag_hash;

    if (pid < 0) {
        uint4 ff4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        for (uint32_t i = tid; i < h4; i += bsz) { shd[i] = ff4; thd[i] = ff4; }
        block_zero_bytes(dst.syms, 0, (size_t)dst.max_syms * sizeof(SymRec), tid, bsz);
        block_zero_bytes(dst.data, 0, (size_t)dst.data_cap, tid, bsz);
        return;
    }
    const TuEnv& src = d_pch_envs[(uint32_t)pid];

    uint32_t nt = (src.num_types  < dst.max_types)  ? src.num_types  : dst.max_types;
    uint32_t nf = (src.num_fields < dst.max_fields) ? src.num_fields : dst.max_fields;
    uint32_t np = (src.num_params < dst.max_params) ? src.num_params : dst.max_params;
    uint32_t ns = (src.num_syms   < dst.max_syms)   ? src.num_syms   : dst.max_syms;
    for (uint32_t i = tid; i < nt; i += bsz) dst.types[i]  = src.types[i];
    for (uint32_t i = tid; i < nf; i += bsz) dst.fields[i] = src.fields[i];
    for (uint32_t i = tid; i < np; i += bsz) dst.params[i] = src.params[i];
    for (uint32_t i = tid; i < ns; i += bsz) dst.syms[i]   = src.syms[i];
    // Zero ONLY the unused tail [ns .. dst.max_syms) instead of double-writing all of d_all_syms!
    block_zero_bytes(dst.syms, (size_t)ns * sizeof(SymRec), (size_t)dst.max_syms * sizeof(SymRec), tid, bsz);

    // Copy sym_hash & tag_hash (uint4 vectorized!)
    const uint4* shs = (const uint4*)src.sym_hash;
    const uint4* ths = (const uint4*)src.tag_hash;
    for (uint32_t i = tid; i < h4; i += bsz) { shd[i] = shs[i]; thd[i] = ths[i]; }

    uint32_t rsz = (src.rodata_size <= dst.rodata_cap) ? src.rodata_size : dst.rodata_cap;
    for (uint32_t i = tid; i < rsz; i += bsz) dst.rodata[i] = src.rodata[i];
    uint32_t dsz = (src.data_size <= dst.data_cap) ? src.data_size : dst.data_cap;
    for (uint32_t i = tid; i < dsz; i += bsz) dst.data[i] = src.data[i];
    block_zero_bytes(dst.data, (size_t)dsz, (size_t)dst.data_cap, tid, bsz);
    uint32_t ndr = (src.num_data_relocs <= dst.max_data_relocs) ? src.num_data_relocs : dst.max_data_relocs;
    for (uint32_t i = tid; i < ndr; i += bsz) dst.data_relocs[i] = src.data_relocs[i];
    uint32_t ssz = (src.synth_used <= dst.synth_cap) ? src.synth_used : dst.synth_cap;
    for (uint32_t i = tid; i < ssz; i += bsz) dst.synth_names[i] = src.synth_names[i];
    uint32_t ncs = (src.num_custom_secs <= dst.max_custom_secs) ? src.num_custom_secs : dst.max_custom_secs;
    for (uint32_t i = tid; i < ncs; i += bsz) dst.custom_secs[i] = src.custom_secs[i];
    uint32_t ncd = (src.num_cdata_items <= dst.max_cdata_items) ? src.num_cdata_items : dst.max_cdata_items;
    for (uint32_t i = tid; i < ncd; i += bsz) dst.cdata_items[i] = src.cdata_items[i];
    uint32_t asz = (src.asm_text_used <= dst.asm_text_cap) ? src.asm_text_used : dst.asm_text_cap;
    for (uint32_t i = tid; i < asz; i += bsz) dst.asm_text[i] = src.asm_text[i];

    uint32_t nj = d_pch_fcnt[(uint32_t)pid];
    if (nj > max_jobs_per_tu) nj = max_jobs_per_tu;
    const FuncJob* sj = d_pch_raw_jobs + (size_t)((uint32_t)pid) * pch_max_jobs;
    FuncJob*       dj = d_raw_jobs     + (size_t)tu * max_jobs_per_tu;
    for (uint32_t i = tid; i < nj; i += bsz) {
        FuncJob fj = sj[i];
        fj.tu_id = tu;
        dj[i] = fj;
    }

    if (tid == 0) {
        dst.num_types       = nt;
        dst.num_fields      = nf;
        dst.init_error_len  = src.init_error_len;
        dst.init_error_off  = src.init_error_off | 0x40000000u;
        dst.num_params      = np;
        dst.num_syms        = ns;
        dst.rodata_size     = rsz;
        dst.data_size       = dsz;
        dst.bss_size        = src.bss_size;
        dst.data_align      = src.data_align;
        dst.num_data_relocs = ndr;
        dst.synth_used      = ssz;
        dst.num_custom_secs = ncs;
        dst.num_cdata_items = ncd;
        dst.asm_text_used   = src.asm_text_used; // more than its room if the shared header alone doesn't fit
        dst.num_top_asms    = src.num_top_asms;
        for (uint32_t i = 0; i < src.num_top_asms && i < 64u; i++) {
            dst.top_asm_offs[i] = src.top_asm_offs[i];
            dst.top_asm_lens[i] = src.top_asm_lens[i];
        }
        dst.has_real_asm    = src.has_real_asm;
        dst.pack_align      = src.pack_align;
        dst.pack_sp         = src.pack_sp;
        for (int i = 0; i < 8; i++) dst.pack_stk[i] = src.pack_stk[i];
        d_tu_func_counts[tu] = nj;
    }
}

// Finds the declarations of the segments, see SharedText. A part is up to PRE_PART tokens of one segment, for one worker.
static constexpr uint32_t PRE_PART = 2048u;
struct PrePart { uint32_t seg, k, n; };
__global__ void k_count_parts(const TuDesc* __restrict__ d_segs, uint32_t n_segs, uint32_t* __restrict__ d_n) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s <= n_segs; s += gridDim.x * blockDim.x) d_n[s] = s < n_segs ? std::max(1u, d_segs[s].tok_count / PRE_PART) : 0u;
}
__global__ void k_list_parts(const uint32_t* __restrict__ d_first, uint32_t n_segs, PrePart* __restrict__ d_parts) {
    for (uint32_t s = blockIdx.x * blockDim.x + threadIdx.x; s < n_segs; s += gridDim.x * blockDim.x) {
        const uint32_t a = d_first[s], n = d_first[s + 1u] - a;
        for (uint32_t k = 0u; k < n; k++) d_parts[a + k] = {s, k, n};
    }
}
// A declaration has two tokens at least, so half of the number of a part's first token is a place for its list.
__host__ __device__ __forceinline__ uint32_t pre_part_room(uint32_t first_token, uint32_t part) { return first_token / 2u + part * 4u; }
__global__ __launch_bounds__(32, 10) void k_decl_prescan(TokenStreamSoA ts, const PrePart* __restrict__ d_parts, uint32_t n_parts, uint32_t* __restrict__ d_next, PreDeclItem* __restrict__ d_items, uint32_t* __restrict__ d_place, uint32_t* __restrict__ d_cnts) {
    __shared__ uint32_t s_part;
    const uint32_t lane = threadIdx.x;
    while (true) {
        if (lane == 0) s_part = atomicAdd(d_next, 1u);
        __syncwarp();
        const uint32_t p = s_part;
        if (p >= n_parts) return;
        const PrePart part = d_parts[p];
        const uint32_t start = ts.shared.d_desc[part.seg].tok_start, count = ts.shared.d_desc[part.seg].tok_count, end = start + count, step = count / part.n;
        const uint32_t from = part.k == 0u ? start : find_safe_tu_cut_warp(ts, start + part.k * step, start, end, lane);
        const uint32_t to = part.k + 1u == part.n ? end : find_safe_tu_cut_warp(ts, start + (part.k + 1u) * step, start, end, lane);
        uint32_t cnt = 0u;
        const uint32_t place = pre_part_room(from, p);
        if (from < to) run_giant_tu_prescan_warp(ts, from, to, d_items + place, (to - from) / 2u + 4u, cnt, lane);
        if (lane == 0) { d_place[p] = place; d_cnts[p] = cnt; }
        __syncwarp();
    }
}
// Moves the lists together. d_first: the number of the first declaration of each part
__global__ void k_pack_items(const PreDeclItem* __restrict__ d_items, const uint32_t* __restrict__ d_place, const uint32_t* __restrict__ d_cnts, const uint32_t* __restrict__ d_first, uint32_t n_parts, PreDeclItem* __restrict__ d_out) {
    for (uint32_t p = blockIdx.x; p < n_parts; p += gridDim.x)
        for (uint32_t i = threadIdx.x; i < d_cnts[p]; i += blockDim.x) d_out[d_first[p] + i] = d_items[d_place[p] + i];
}
// How many declarations each entry of SharedText::d_segs has, and each file
__global__ void k_count_uses(SharedText st, const uint32_t* __restrict__ d_seg_parts, const uint32_t* __restrict__ d_first, uint32_t* __restrict__ d_n) {
    for (uint32_t k = blockIdx.x * blockDim.x + threadIdx.x; k <= st.n_uses; k += gridDim.x * blockDim.x) {
        const uint32_t s = k < st.n_uses ? st.d_segs[k] : 0u;
        d_n[k] = k < st.n_uses ? d_first[d_seg_parts[s + 1u]] - d_first[d_seg_parts[s]] : 0u;
    }
}
__global__ void k_count_windows(SharedText st, const uint32_t* __restrict__ d_use_first, uint32_t num_tus, uint32_t* __restrict__ d_n) {
    for (uint32_t t = blockIdx.x * blockDim.x + threadIdx.x; t <= num_tus; t += gridDim.x * blockDim.x)
        d_n[t] = t < num_tus ? (d_use_first[st.d_tu_segs[t + 1u]] - d_use_first[st.d_tu_segs[t]] + PRE_WINDOW - 1u) / PRE_WINDOW : 0u;
}
__global__ void k_list_windows(SharedText st, const uint32_t* __restrict__ d_use_first, const uint32_t* __restrict__ d_file_windows, uint32_t num_tus, uint32_t* __restrict__ d_base, uint32_t* __restrict__ d_cnts, uint32_t* __restrict__ d_file_of) {
    for (uint32_t t = blockIdx.x; t < num_tus; t += gridDim.x) {
        const uint32_t first = d_use_first[st.d_tu_segs[t]], n = d_use_first[st.d_tu_segs[t + 1u]] - first, w0 = d_file_windows[t], w1 = d_file_windows[t + 1u];
        for (uint32_t w = w0 + threadIdx.x; w < w1; w += blockDim.x) {
            const uint32_t at = (w - w0) * PRE_WINDOW;
            d_base[w] = first + at; d_cnts[w] = std::min(PRE_WINDOW, n - at); d_file_of[w] = t;
        }
    }
}
// Writes the declarations of all files, each with its number in the file, and counts the kinds that need room elsewhere:
// d_kinds[0] functions, [1] structs, [2] variables.
__global__ __launch_bounds__(PRE_WINDOW) void k_file_items(SharedText st, const uint32_t* __restrict__ d_seg_parts, const uint32_t* __restrict__ d_first, const PreDeclItem* __restrict__ d_packed, const uint32_t* __restrict__ d_use_first,
                                                           const uint32_t* __restrict__ d_base, const uint32_t* __restrict__ d_cnts, const uint32_t* __restrict__ d_file_of, uint32_t n_windows, PreDeclItem* __restrict__ d_items, uint32_t* __restrict__ d_kinds) {
    __shared__ uint32_t s_use, s_kinds[3];
    const uint32_t lane = threadIdx.x;
    for (uint32_t w = blockIdx.x; w < n_windows; w += gridDim.x) {
        const uint32_t base = d_base[w], n = d_cnts[w], file = d_file_of[w], uses = st.d_tu_segs[file], end = st.d_tu_segs[file + 1u];
        if (lane == 0) { // the last use that begins at or before the first declaration
            uint32_t lo = uses, hi = end;
            while (hi - lo > 1u) { const uint32_t mid = (lo + hi) / 2u; if (d_use_first[mid] <= base) lo = mid; else hi = mid; }
            s_use = lo;
            s_kinds[0] = s_kinds[1] = s_kinds[2] = 0u;
        }
        __syncthreads();
        if (lane < n) {
            const uint32_t at = base + lane;
            uint32_t lo = s_use, hi = lo + 1u;
            for (uint32_t step = 1u; hi < end && d_use_first[hi] <= at; step *= 2u) { lo = hi; hi = std::min(hi + step, end); }
            while (hi - lo > 1u) { const uint32_t mid = (lo + hi) / 2u; if (d_use_first[mid] <= at) lo = mid; else hi = mid; }
            PreDeclItem it = d_packed[d_first[d_seg_parts[st.d_segs[lo]]] + at - d_use_first[lo]];
            it.order = at - d_use_first[uses];
            d_items[at] = it;
            const uint32_t kind = it.meta >> 24;
            if (kind == PRE_FUNC || kind == PRE_EXTERN_TYPEOF || kind == PRE_ADDRESSABLE) atomicAdd(&s_kinds[0], 1u);
            else if (kind == PRE_STRUCT) atomicAdd(&s_kinds[1], 1u);
            else if (kind == PRE_VAR) atomicAdd(&s_kinds[2], 1u);
        }
        __syncthreads();
        if (lane < 3u && s_kinds[lane]) atomicAdd(&d_kinds[lane], s_kinds[lane]);
        __syncthreads();
    }
}

// The declarations of all files of a batch. A window is up to PRE_WINDOW of one file.
struct FileItems {
    uint32_t n_items, n_windows, kinds[3], asm_room; // kinds: see k_file_items(). asm_room: the most room that the asm texts outside of functions need in a file
    PreDeclItem* items;
    uint32_t *base, *cnts, *file_of; // of each window: its first declaration, how many, the file
    uint32_t* file_windows;          // [files + 1]: the first window of each file
};

// The lengths of all asm texts outside of functions, see measure_top_asm(). d_most: the most room in a file
__global__ void k_top_asm_measure(TokenStreamSoA ts, FileItems f, uint32_t* __restrict__ d_room, uint32_t* __restrict__ d_most) {
    const uint32_t w = blockIdx.x;
    if (w >= f.n_windows) return;
    PreDeclItem* items = f.items + f.base[w];
    uint32_t room = 0u;
    for (uint32_t i = threadIdx.x; i < f.cnts[w]; i += blockDim.x) if (items[i].meta >> 24 == PRE_TOP_ASM) room += measure_top_asm(ts, items[i]);
    if (room) atomicMax(d_most, atomicAdd(&d_room[f.file_of[w]], room) + room);
}

// Writes these texts to the places that k_decl_pass has given them.
__global__ void k_top_asm_copy(TokenStreamSoA ts, FileItems f, const TuEnv* __restrict__ d_envs) {
    const uint32_t w = blockIdx.x;
    if (w >= f.n_windows) return;
    char* text = d_envs[f.file_of[w]].asm_text;
    const PreDeclItem* items = f.items + f.base[w];
    for (uint32_t i = threadIdx.x; i < f.cnts[w]; i += blockDim.x) {
        const PreDeclItem& it = items[i];
        if (it.meta >> 24 != PRE_TOP_ASM || !(it.meta & TOP_ASM_COPY)) continue;
        uint32_t p = it.extra;
        for (uint32_t t = it.aux0; t < it.aux1; t++) p += decode_asm_str(ts, t, text + p);
        text[p] = '\n';
    }
}

// Persistent LPT work-stealing 32-Thread Warp-Cooperative Phase 3A Decl Pass!
// Uses ~9 KB SMEM (256 sym + 128 tag + ConstEval stacks + 32-func batch) -> 7 blocks/SM
__global__ __launch_bounds__(32, 7) void k_decl_pass(
    TokenStreamSoA ts,
    TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_tu_order,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t* __restrict__ d_tu_func_counts,
    DeclScratch* __restrict__ d_decl_scratches,
    DeferredFuncDecl* __restrict__ d_deferred,
    uint32_t* __restrict__ d_deferred_cnt,
    uint32_t max_deferred,
    DeferredStructDef* __restrict__ d_def_structs,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_trace = nullptr,
    DeferredGlobalInit* __restrict__ d_def_inits = nullptr,
    uint32_t* __restrict__ d_def_init_cnt = nullptr,
    uint32_t max_def_inits = 0,
    FileItems files = {})
{
    __shared__ DeclHotCache s_hot;
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_slot;
    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    DeclScratch* my_dscr = &d_decl_scratches[wid];
    while (true) {
        if (lane == 0) s_slot = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t slot = s_slot;
        if (slot >= num_tus) break;
        uint32_t tu = d_tu_order ? d_tu_order[slot] : slot;
        uint64_t t0 = (lane == 0 && d_trace) ? clock64() : 0ULL;
        // 32-lane parallel SMEM hot-cache clear (~12 cycles!)
        for (uint32_t i = lane; i < DHC_SYM_CAP; i += 32u) s_hot.sym_meta[i] = 0u;
        for (uint32_t i = lane; i < DHC_TAG_CAP; i += 32u) s_hot.tag_len[i]  = 0u;
        __syncwarp();
        uint32_t init_jobs = 0;
        uint32_t cnt = 0;
        if (lane == 0) {
            d_envs[tu].hot_cache = &s_hot;
            init_jobs = d_tu_func_counts[tu];
            cnt = init_jobs;
        }
        uint32_t stats3a[3] = {0u, 0u, 0u};
        run_tu_decl_pass_dev_warp(
            ts, d_tus[tu], d_envs[tu], d_raw_jobs + (size_t)tu * max_jobs_per_tu,
            max_jobs_per_tu, cnt, my_dscr, init_jobs, s_ws,
            d_deferred, d_deferred_cnt, max_deferred,
            d_def_structs, d_def_struct_cnt, max_def_structs,
            d_def_inits, d_def_init_cnt, max_def_inits,
            d_trace ? stats3a : nullptr, files.items, files.base, files.cnts, files.file_windows[tu], files.file_windows[tu + 1u]);
        if (lane == 0) {
            d_envs[tu].hot_cache = nullptr;
            d_tu_func_counts[tu] = cnt;
            d_tus[tu].func_count = cnt;
            if (d_trace) {
                uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
                if (kclk > atomicMax(d_trace + 0, kclk)) {
                    d_trace[1] = tu;
                    d_trace[2] = d_tus[tu].tok_count;
                    d_trace[3] = stats3a[0];
                    d_trace[4] = stats3a[1];
                    d_trace[5] = stats3a[2];
                }
            }
        }
        __syncwarp();
    }
}

// Phase 3B-Struct Part 1A (TIER-1 FAST PATH): Ultra-Lean 32-Thread SMEM Parser (no stack)
// Captures ~78% of all structs (<=12 simple fields) in ~1.3ms/wave with ZERO warp divergence!
__global__ __launch_bounds__(32, 8) void k_decl_deferred_structs_fast(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_slow_structs,
    uint32_t* __restrict__ d_slow_cnt)
{
    __shared__ FieldRec s_fbuf[32 * 12]; // 12,288 B SMEM -> 8 blocks/SM = 98 KB SMEM (256 threads/SM, STACK=0)!
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    if (n == 0u) return;
    uint32_t n_chunks = (n + 31u) >> 5;
    uint32_t lane = threadIdx.x;
    FieldRec* my_fbuf = s_fbuf + lane * 12u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t idx = (c << 5) + lane;
        bool need_slow = false;
        if (idx < n) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                if (!run_deferred_struct_parse_fast_dev(ts, def, d_envs[def.tu_id], my_fbuf, 12u)) {
                    need_slow = true;
                }
            }
        }
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, need_slow);
        if (smask != 0u) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(d_slow_cnt, (uint32_t)__popc(smask));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (need_slow) {
                uint32_t off = (uint32_t)__popc(smask & ((1u << lane) - 1u));
                if (base + off < max_def_structs) d_slow_structs[base + off] = idx;
            }
        }
    }
}

// Phase 3B-Struct Part 1B (SLOW PATH): Zero-divergence 1-thread-per-block parser
__global__ void k_decl_deferred_structs_slow(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_slow_structs,
    uint32_t n_slow,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_next_struct,
    TuEnv* __restrict__ d_envs,
    DeclScratch* __restrict__ d_decl_scratches)
{
    if (n_slow == 0u) return;
    DeclScratch* my_dscr = &d_decl_scratches[blockIdx.x];
    uint32_t step = (n_slow > 512u) ? 4u : 1u;
    while (true) {
        uint32_t base = atomicAdd(d_next_struct, step);
        if (base >= n_slow) break;
        uint32_t end = (base + step < n_slow) ? (base + step) : n_slow;
        for (uint32_t slot = base; slot < end; slot++) {
            uint32_t idx = d_slow_structs[slot];
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], my_dscr,
                                              d_def_structs, d_def_struct_cnt, max_def_structs);
            }
        }
    }
}

// Phase 3B-Struct Part 1 (legacy all-in-one, kept for PCH): Zero-divergence 1-thread-per-block parallel field-list parser
__global__ void k_decl_deferred_structs(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_next_struct,
    TuEnv* __restrict__ d_envs,
    DeclScratch* __restrict__ d_decl_scratches)
{
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    if (n == 0u) return;
    DeclScratch* my_dscr = &d_decl_scratches[blockIdx.x];
    while (true) {
        uint32_t base = atomicAdd(d_next_struct, 8u);
        if (base >= n) break;
        uint32_t end = (base + 8u < n) ? (base + 8u) : n;
        for (uint32_t idx = base; idx < end; idx++) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], my_dscr,
                                              d_def_structs, d_def_struct_cnt, max_def_structs);
            }
        }
    }
}

// Phase 3B-Struct Part 2 (Pass 0): Parallel SysV AMD64 byte/bitfield layout + compact active-list emission!
__global__ void k_layout_deferred_structs(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t pass_tag,
    uint32_t force_complete,
    uint32_t* __restrict__ d_pend_out,
    uint32_t* __restrict__ d_pend_cnt)
{
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < n; base += gridDim.x * blockDim.x) {
        uint32_t i = base + lane;
        bool still_pend = false;
        if (i < n) {
            DeferredStructDef& def = d_def_structs[i];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
                if (!def.done) still_pend = true;
                if (def.parsed == STRUCT_WAITS) atomicAdd(d_pend_cnt + 1, 1u);
            }
        }
        {
            uint32_t pm = __ballot_sync(0xFFFFFFFFu, still_pend);
            if (pm != 0u) {
                uint32_t wbase = 0u;
                if (lane == 0u) wbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pm));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (still_pend) {
                    uint32_t off = (uint32_t)__popc(pm & ((1u << lane) - 1u));
                    if (wbase + off < max_def_structs) d_pend_out[wbase + off] = i;
                }
            }
        }
    }
}

// Phase 3B-Struct Part 2 (later passes): Active-list-only layout pass (reads ONLY still-incomplete structs!)
__global__ void k_layout_deferred_structs_list(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_pend_in,
    uint32_t n_in,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t pass_tag,
    uint32_t force_complete,
    uint32_t* __restrict__ d_pend_out,
    uint32_t* __restrict__ d_pend_cnt)
{
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < n_in; base += gridDim.x * blockDim.x) {
        uint32_t slot = base + lane;
        uint32_t idx = (slot < n_in) ? d_pend_in[slot] : 0u;
        bool still_pend = false;
        if (slot < n_in) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
                if (!def.done) still_pend = true;
                if (def.parsed == STRUCT_WAITS) atomicAdd(d_pend_cnt + 1, 1u);
            }
        }
        {
            uint32_t pm = __ballot_sync(0xFFFFFFFFu, still_pend);
            if (pm != 0u) {
                uint32_t wbase = 0u;
                if (lane == 0u) wbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pm));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (still_pend) {
                    uint32_t off = (uint32_t)__popc(pm & ((1u << lane) - 1u));
                    if (wbase + off < max_def_structs) d_pend_out[wbase + off] = idx;
                }
            }
        }
    }
}

// Reads the members of the structs that waited for the size of another type, as far as it is known now; with `force`, of all.
__global__ void k_read_waiting_structs(
    TokenStreamSoA ts, DeferredStructDef* __restrict__ d_defs, const uint32_t* __restrict__ d_pend, uint32_t n, uint32_t* __restrict__ d_def_cnt,
    uint32_t max_defs, TuEnv* __restrict__ d_envs, DeclScratch* __restrict__ d_scratch, uint32_t force)
{
    for (uint32_t i = blockIdx.x; i < n; i += gridDim.x) {
        DeferredStructDef& def = d_defs[d_pend[i]];
        TuEnv& env = d_envs[def.tu_id];
        if (def.done || def.parsed != STRUCT_WAITS || !(force || struct_can_be_read(ts, def, env))) continue;
        def.parsed = 0;
        run_deferred_struct_parse_dev(ts, def, env, &d_scratch[blockIdx.x], d_defs, d_def_cnt, max_defs);
    }
}

// Phase 3B (PCH eager): Massively parallel high-occupancy TU-chunked deferred function signature parser on all cores
__global__ __launch_bounds__(32, 10) void k_decl_deferred_funcs(
    TokenStreamSoA ts,
    DeferredFuncDecl* __restrict__ d_deferred,
    const uint32_t* __restrict__ d_deferred_cnt,
    uint32_t max_deferred,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu)
{
    __shared__ FuncParamRec s_pbuf[32 * 8]; // 6,144 B SMEM -> 10 blocks/SM = 320 threads/SM!
    uint32_t n_def = *d_deferred_cnt;
    if (n_def > max_deferred) n_def = max_deferred;
    uint32_t n_chunks = (n_def + 31u) >> 5;
    FuncParamRec* my_pbuf = s_pbuf + threadIdx.x * 8u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t i = (c << 5) + threadIdx.x;
        if (i >= n_def) continue;
        const DeferredFuncDecl& df = d_deferred[i];
        if (df.skip) continue;
        run_deferred_func_decl_dev(ts, df, d_envs[df.tu_id],
                                   d_raw_jobs + (size_t)df.tu_id * max_jobs_per_tu, my_pbuf, 8u, d_deferred);
    }
}

// Phase 3B-Func LAZY (Post-BFS!): Parses signatures ONLY for BFS-alive functions & prototypes actually referenced by live code!
// Cuts 4.87M raw deferred funcs down to ~200K (~20x fewer signatures parsed & TypeRec/ParamRec writes!)
__global__ __launch_bounds__(32, 10) void k_decl_deferred_funcs_lazy(
    TokenStreamSoA ts,
    DeferredFuncDecl* __restrict__ d_deferred,
    const uint32_t* __restrict__ d_live_def_idx,
    uint32_t n_live_def,
    uint32_t max_deferred,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_foff)
{
    __shared__ FuncParamRec s_pbuf[32 * 8]; // 6,144 B SMEM -> 10 blocks/SM = 320 threads/SM!
    uint32_t n_chunks = (n_live_def + 31u) >> 5;
    FuncParamRec* my_pbuf = s_pbuf + threadIdx.x * 8u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t slot = (c << 5) + threadIdx.x;
        if (slot >= n_live_def) continue;
        uint32_t didx = d_live_def_idx[slot];
        if (didx >= max_deferred) continue;
        const DeferredFuncDecl& df = d_deferred[didx];
        if (df.skip) continue;
        FuncJob* tu_jobs = (df.job_slot != UINT32_MAX) ? (d_flat_raw + d_foff[df.tu_id]) : nullptr;
        run_deferred_func_decl_dev(ts, df, d_envs[df.tu_id], tu_jobs, my_pbuf, 8u, d_deferred);
    }
}

// Multi-Warp Expansion for Giant Phase 3B-Init Arrays & Structs (>4096 tokens):
// 1. Giant TY_STRUCT of braced array fields (e.g. FFmpeg `twinvqdec.c` `tab`, 195K tokens, 79 fields!) -> 1 warp per field on all cores
// 2. 2D int-expr arrays (e.g. Linux `crc32table_be[8][256]`) -> expand into R independent 1D row sub-jobs!
// 3. 1D positional braced arrays (e.g. FFmpeg `avcodec_options[]`) -> split into 8-16 warp-parallel slice sub-jobs!
__global__ void k_expand_big_inits(
    TokenStreamSoA ts,
    DeferredGlobalInit* __restrict__ d_inits,
    uint32_t orig_n,
    uint32_t* __restrict__ d_init_cnt,
    uint32_t max_def_inits,
    const TuEnv* __restrict__ d_envs)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= orig_n) return;
    DeferredGlobalInit di = d_inits[i];
    if (di.pad[0] != 0u || di.rbrace <= di.lbrace + 4096u || __ldg(ts.d_kind + di.lbrace) != TK_LBRACE) return;

    const TuEnv& env = d_envs[di.tu_id];
    if (di.decl_tid >= env.max_types) return;
    const TypeRec& vt = env.types[di.decl_tid];
    const uint8_t* kinds = ts.d_kind;
    if (!ts.d_match) return;

    // Case 0: Giant TY_STRUCT of braced fields (e.g. FFmpeg twinvqdec.c `tab`, 79 designated array fields = 195K tokens!)
    if (vt.kind == TY_STRUCT && vt.is_complete && vt.members_count >= 2u) {
        uint32_t p = di.lbrace + 1u;
        uint32_t fidx = 0u;
        uint32_t n_sub = 0u;
        uint64_t seen0 = 0ULL, seen1 = 0ULL;
        int32_t  last_fidx = -1;
        bool ok = true;
        while (p < di.rbrace) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_DOT) {
                if (p + 3u >= di.rbrace || __ldg(kinds + p + 1u) != TK_IDENT || __ldg(kinds + p + 2u) != TK_ASSIGN) {
                    ok = false; break;
                }
                uint64_t fh = __ldg(ts.d_val + p + 1u);
                uint32_t fl = __ldg(ts.d_len + p + 1u);
                uint32_t found = vt.members_count;
                for (uint32_t m = 0u; m < vt.members_count; m++) {
                    const FieldRec& cf = env.fields[vt.members_start + m];
                    if (!cf.is_anon && cf.name_hash == fh && cf.name_len == fl) { found = m; break; }
                }
                if (found >= vt.members_count) { ok = false; break; }
                fidx = found;
                p += 3u;
            }
            if (fidx >= vt.members_count) { ok = false; break; }
            const FieldRec& f = env.fields[vt.members_start + fidx];
            if (f.bit_width > 0 || f.is_anon || f.type_id >= env.max_types) { ok = false; break; }
            const TypeRec& ft = env.types[f.type_id];
            if (!ft.is_complete || ft.size == 0u) { ok = false; break; }
            if (__ldg(kinds + p) != TK_LBRACE) { ok = false; break; }
            uint32_t er = ts.d_match[p];
            if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
            // Guarantee zero duplicate writes to the same field!
            if (fidx < 64u) {
                uint64_t bit = 1ULL << fidx;
                if (seen0 & bit) { ok = false; break; }
                seen0 |= bit;
            } else if (fidx < 128u) {
                uint64_t bit = 1ULL << (fidx - 64u);
                if (seen1 & bit) { ok = false; break; }
                seen1 |= bit;
            } else {
                if ((int32_t)fidx <= last_fidx) { ok = false; break; }
            }
            last_fidx = (int32_t)fidx;
            n_sub++;
            fidx++;
            p = er + 1u;
            if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        if (ok && n_sub >= 2u) {
            uint32_t base = atomicAdd(d_init_cnt, n_sub);
            if (base + n_sub <= max_def_inits) {
                p = di.lbrace + 1u;
                fidx = 0u;
                uint32_t k = 0u;
                while (p < di.rbrace && k < n_sub) {
                    if (__ldg(kinds + p) == TK_DOT) {
                        uint64_t fh = __ldg(ts.d_val + p + 1u);
                        uint32_t fl = __ldg(ts.d_len + p + 1u);
                        for (uint32_t m = 0u; m < vt.members_count; m++) {
                            const FieldRec& cf = env.fields[vt.members_start + m];
                            if (!cf.is_anon && cf.name_hash == fh && cf.name_len == fl) { fidx = m; break; }
                        }
                        p += 3u;
                    }
                    const FieldRec& f = env.fields[vt.members_start + fidx];
                    const TypeRec& ft = env.types[f.type_id];
                    uint32_t er = ts.d_match[p];
                    d_inits[base + k++] = { di.tu_id, di.sid, f.type_id, di.doff + f.offset,
                                            ft.size, di.al, p, er, di.vsec, {0, 0, 0} };
                    fidx++;
                    p = er + 1u;
                    if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                }
                d_inits[i].pad[0] = 255u; // mark original struct init expanded!
            }
        }
        return;
    }

    if (vt.kind != TY_ARRAY || !vt.is_complete || vt.base >= env.max_types) return;
    const TypeRec& et = env.types[vt.base];
    if (et.size == 0u) return;

    uint8_t fk1 = __ldg(kinds + di.lbrace + 1u);

    // Case 2b: Designated braced STRUCT array `[idx] = { ... }, [idx] = { ... }` (e.g. FFmpeg `av_pix_fmt_descriptors`, 18K tokens!)
    // Every element has its own explicit `[idx] =` designator -> every slice shares `di.doff` and runs across 8-16 warps in parallel!
    if (fk1 == TK_LBRACK && et.kind == TY_STRUCT) {
        uint32_t p = di.lbrace + 1u;
        uint32_t nelems = 0u;
        bool ok = true;
        while (p < di.rbrace) {
            if (__ldg(kinds + p) != TK_LBRACK) { ok = false; break; }
            uint32_t q = p + 1u;
            uint32_t qlim = (p + 64u < di.rbrace) ? (p + 64u) : di.rbrace;
            int brd = 1;
            while (q < qlim && brd > 0) {
                uint8_t qk = __ldg(kinds + q);
                if (qk == TK_LBRACK) brd++;
                else if (qk == TK_RBRACK) brd--;
                else if (qk == TK_ELLIPSIS) { ok = false; break; }
                if (brd > 0) q++;
            }
            if (!ok || brd != 0 || q + 2u >= di.rbrace || __ldg(kinds + q + 1u) != TK_ASSIGN ||
                __ldg(kinds + q + 2u) != TK_LBRACE) { ok = false; break; }
            uint32_t er = ts.d_match[q + 2u];
            if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
            nelems++;
            p = er + 1u;
            if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        if (ok && nelems >= 32u) {
            uint32_t S = (nelems >= 64u && (di.rbrace - di.lbrace) > 12288u) ? 16u : 8u;
            uint32_t per = (nelems + S - 1u) / S;
            uint32_t actual_s = (nelems + per - 1u) / per;
            uint32_t base = atomicAdd(d_init_cnt, actual_s);
            if (base + actual_s <= max_def_inits) {
                p = di.lbrace + 1u;
                uint32_t el = 0u;
                for (uint32_t s = 0u; s < actual_s; s++) {
                    uint32_t s_tok_start = p;
                    uint32_t s_tok_end   = p;
                    uint32_t target = (el + per < nelems) ? (el + per) : nelems;
                    while (el < target) {
                        uint32_t q = p + 1u;
                        int brd = 1;
                        while (q < di.rbrace && brd > 0) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LBRACK) brd++; else if (qk == TK_RBRACK) brd--;
                            if (brd > 0) q++;
                        }
                        uint32_t er = ts.d_match[q + 2u];
                        s_tok_end = er + 1u;
                        p = er + 1u;
                        if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                        el++;
                    }
                    d_inits[base + s] = { di.tu_id, di.sid, di.decl_tid, di.doff,
                                          di.sz, di.al, s_tok_start, s_tok_end, di.vsec, {1, 0, 0} };
                }
                d_inits[i].pad[0] = 255u; // mark original expanded!
            }
        }
        return;
    }

    if (fk1 != TK_LBRACE) return;

    // Validate all outer elements are positional `{ ... }` with valid d_match (no `[idx]=` designators!)
    uint32_t p = di.lbrace + 1u;
    uint32_t nelems = 0u;
    bool ok = true;
    while (p < di.rbrace) {
        if (__ldg(kinds + p) != TK_LBRACE) { ok = false; break; }
        uint32_t er = ts.d_match[p];
        if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
        nelems++;
        p = er + 1u;
        if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
    }
    if (!ok || nelems == 0u || nelems > vt.array_len) return;

    // Case 1: 2D/3D positional array with <=16 outer rows (e.g. Linux `crc32table_be[8][256]`, FFmpeg `long_codes_def[3][125][224]`)!
    if (et.kind == TY_ARRAY && et.is_complete && nelems >= 2u && nelems <= 16u) {
        uint32_t base = atomicAdd(d_init_cnt, nelems);
        if (base + nelems <= max_def_inits) {
            p = di.lbrace + 1u;
            for (uint32_t r = 0; r < nelems; r++) {
                uint32_t er = ts.d_match[p];
                d_inits[base + r] = { di.tu_id, di.sid, vt.base, di.doff + r * et.size,
                                      et.size, di.al, p, er, di.vsec, {0, 0, 0} };
                p = er + 1u;
                if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
            }
            d_inits[i].pad[0] = 255u; // mark original expanded!
        }
        return;
    }

    // Case 2: 1D positional braced STRUCT array (e.g. FFmpeg `avcodec_options[]`) -> split into 8-16 warp-sized slices!
    // (Skip pure-numeric 2D arrays so they stay on fast 32-lane `warp_exec_flat_struct_or_2d`!)
    if (et.kind == TY_STRUCT && nelems >= 32u) {
        uint32_t S = (nelems >= 64u && (di.rbrace - di.lbrace) > 16384u) ? 16u : 8u;
        uint32_t per = (nelems + S - 1u) / S;
        uint32_t actual_s = (nelems + per - 1u) / per;
        uint32_t base = atomicAdd(d_init_cnt, actual_s);
        if (base + actual_s <= max_def_inits) {
            p = di.lbrace + 1u;
            uint32_t el = 0u;
            for (uint32_t s = 0; s < actual_s; s++) {
                uint32_t s_start_el = el;
                uint32_t s_tok_start = p;
                uint32_t s_tok_end = p;
                uint32_t target = (el + per < nelems) ? (el + per) : nelems;
                while (el < target) {
                    uint32_t er = ts.d_match[p];
                    s_tok_end = er + 1u;
                    p = er + 1u;
                    if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                    el++;
                }
                d_inits[base + s] = { di.tu_id, di.sid, di.decl_tid, di.doff + s_start_el * et.size,
                                      di.sz, di.al, s_tok_start, s_tok_end, di.vsec, {1, 0, 0} };
            }
            d_inits[i].pad[0] = 255u; // mark original expanded!
        }
    }
}

__global__ void k_extract_init_lens(
    const DeferredGlobalInit* __restrict__ d_inits, uint32_t n,
    uint32_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d_keys[i] = (d_inits[i].pad[0] == 255u) ? 0u : (d_inits[i].rbrace - d_inits[i].lbrace);
        d_vals[i] = i;
    }
}

// Places the variables that were declared before the size of their type was known, one worker for each file. They go in the
// order of the file, whoever has declared them: k_unplaced_keys gives the keys to sort them by.
static constexpr uint64_t NOT_UNPLACED = ~0ull;
__global__ void k_unplaced_keys(const DeferredGlobalInit* __restrict__ d_inits, uint32_t n, const TuEnv* __restrict__ d_envs, uint64_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const DeferredGlobalInit& di = d_inits[i];
    d_keys[i] = di.pad[0] == INIT_PLACE ? (uint64_t)di.tu_id << 32 | di.order : NOT_UNPLACED;
    d_vals[i] = i;
}
__global__ void k_place_vars(TokenStreamSoA ts, DeferredGlobalInit* __restrict__ d_inits, TuEnv* __restrict__ d_envs, uint32_t num_tus, const uint64_t* __restrict__ d_keys, const uint32_t* __restrict__ d_order, uint32_t n) {
    const uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    auto first_of = [&](uint64_t file) {
        uint32_t lo = 0u, hi = n;
        while (lo < hi) { const uint32_t m = (lo + hi) / 2u; if (d_keys[m] < file << 32) lo = m + 1u; else hi = m; }
        return lo;
    };
    const uint32_t from = first_of(tu), to = first_of(tu + 1u);
    if (from < to) place_vars(ts, d_envs[tu], d_inits, d_order + from, to - from);
}

// Phase 3B-Init: Massively parallel 32-lane warp-cooperative global initializer pass on all cores
// Runs AFTER Phase 3B-Struct so all struct layouts are complete and sym_hash is RO!
__global__ __launch_bounds__(32, 7) void k_decl_deferred_inits(
    TokenStreamSoA ts,
    const DeferredGlobalInit* __restrict__ d_def_inits,
    const uint32_t* __restrict__ d_init_order,
    const uint32_t* __restrict__ d_def_init_cnt,
    uint32_t max_def_inits,
    uint32_t* __restrict__ d_next_init,
    TuEnv* __restrict__ d_envs,
    DeferredFuncDecl* __restrict__ d_deferred = nullptr,
    uint32_t* __restrict__ d_init_trace = nullptr)
{
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_idx;
    uint32_t n = *d_def_init_cnt;
    if (n > max_def_inits) n = max_def_inits;
    if (n == 0u) return;
    uint32_t lane = threadIdx.x;
    while (true) {
        if (lane == 0) s_idx = atomicAdd(d_next_init, 1u);
        __syncwarp();
        uint32_t slot = s_idx;
        if (slot >= n) break;
        uint32_t idx = d_init_order ? d_init_order[slot] : slot;
        const DeferredGlobalInit di = d_def_inits[idx];
        if (di.pad[0] == 255u) continue;
        uint64_t t0 = (lane == 0 && d_init_trace) ? clock64() : 0ULL;
        uint32_t mode_fb = 0u;
        run_deferred_global_init_warp(ts, di, d_envs[di.tu_id], s_ws, lane, d_deferred,
                                      d_init_trace ? &mode_fb : nullptr);
        if (lane == 0 && d_init_trace) {
            if (mode_fb & 1u) atomicAdd(d_init_trace + 6, 1u);
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(d_init_trace + 0, kclk)) {
                const TuEnv& te = d_envs[di.tu_id];
                uint32_t vtk = (di.decl_tid < te.max_types) ? te.types[di.decl_tid].kind : 255u;
                uint32_t etk = (vtk == TY_ARRAY && te.types[di.decl_tid].base < te.max_types)
                               ? te.types[te.types[di.decl_tid].base].kind : 255u;
                d_init_trace[1] = di.tu_id;
                d_init_trace[2] = di.sid;
                d_init_trace[3] = di.rbrace - di.lbrace;
                d_init_trace[4] = (vtk << 8) | etk;
                d_init_trace[5] = mode_fb;
            }
        }
        __syncwarp();
    }
}

// Writes the characters of the long strings, one worker for each string. Each lane decodes one of its tokens.
__global__ __launch_bounds__(256) void k_long_strings(TokenStreamSoA ts, uint32_t n) {
    __shared__ uint32_t s_count[8], s_sum;
    if (blockIdx.x >= n) return;
    const uint32_t lane = threadIdx.x;
    const LongString s = ts.strings->at[blockIdx.x];
    if (!s.env) return;
    uint8_t* const data = s.env->data + s.off;
    const uint32_t cap = s.env->data_cap, room = s.off < cap ? min(s.room, cap - s.off) : 0u;
    uint32_t done = 0u;
    for (uint32_t t = s.first; t < s.end && done < room; t += 256u) {
        const char* text = nullptr;
        uint32_t last = 0u, count = 0u;
        if (t + lane < s.end) {
            text = ts.d_src + __ldg(ts.d_off + t + lane);
            const uint32_t len = __ldg(ts.d_len + t + lane);
            last = len ? len - 1u : 0u;
            for (uint32_t i = 1u; i < last; count++) next_str_char(text, i, last, 1u);
        }
        // How many characters come before those of this lane
        uint32_t before = count;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d *= 2u) { const uint32_t up = __shfl_up_sync(0xFFFFFFFFu, before, d); if (lane % 32u >= d) before += up; }
        if (lane % 32u == 31u) s_count[lane / 32u] = before;
        __syncthreads();
        before += done - count;
        for (uint32_t w = 0u; w < lane / 32u; w++) before += s_count[w];
        if (lane == 0u) { uint32_t all = 0u; for (uint32_t w = 0u; w < 8u; w++) all += s_count[w]; s_sum = all; }
        __syncthreads();
        done += s_sum;
        for (uint32_t i = 1u; i < last && before < room; before++) data[before] = (uint8_t)next_str_char(text, i, last, 1u);
        __syncthreads();
    }
}

__global__ void k_clear_sym_hash_ro(TuEnv* __restrict__ d_envs, uint32_t num_tus) {
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    TuEnv& env = d_envs[tu];
    env.sym_hash_ro   = 0u;
    env.settled_types = env.num_types;
    env.settled_syms  = env.num_syms;
}

// ============================================================
// 3-Stage Zero-Stack-Overhead Post-BFS Inline Classifier (ONLY on ~55K live funcs!)
// ============================================================
// Conservative zero-stack O(N) pre-filter for check_const_p_range(s, e):
// Mirrors check_const_p_range's exact top-level ?: / || / && / & 0 semantics,
// strictly requiring `is_inline_asm == 2` for called functions (not all LINK_STATIC wrappers!)
// and properly skipping sizeof/builtin(...) args without falsely accepting non-const siblings!
// Helper for Pass 1: returns true ONLY if [s, e) actually contains a call `fn(...)`
// to at least one function currently marked `is_inline_asm == 2`!
// (Any expression without such a call is guaranteed to return the exact same `false` as Pass 0!)
__device__ __forceinline__ bool range_calls_any_inline2(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e)
{
    for (uint32_t p = s; p + 1 < e; p++) {
        if (__ldg(f_kind + p) == TK_IDENT && __ldg(f_kind + p + 1) == TK_LPAREN) {
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash,
                                         __ldg(f_val + p), f_src + __ldg(f_off + p), __ldg(f_len + p));
            if (sid >= 0 && __ldg(&env.syms[sid].kind) == SYM_FUNC &&
                __ldg(&env.syms[sid].is_inline_asm) == 2) {
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool fast_atom_may_be_const(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, bool allow_nested_sc)
{
    if (s >= e) return false;
    while (s + 1 < e && __ldg(f_kind + s) == TK_BANG) s++;
    while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }
    if (allow_nested_sc) {
        // Handle 1 nested level of || / && (e.g. `(c>='0' && c<='9') || ...`) without deferring!
        int pd = 0, bd = 0, sd = 0;
        uint32_t n_lor = UINT32_MAX, n_land = UINT32_MAX;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST || tk == TK_AMP) return true;
                if (tk == TK_LOR && n_lor == UINT32_MAX) n_lor = p;
                if (tk == TK_LAND && n_land == UINT32_MAX) n_land = p;
            }
        }
        if (n_lor != UINT32_MAX || n_land != UINT32_MAX) {
            uint8_t want = (n_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? n_lor : n_land;
            pd = 0; bd = 0; sd = 0;
            while (true) {
                if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, seg_s, p, false)) {
                    return true;
                }
                if (p >= e) return false;
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = __ldg(f_kind + p);
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }
    }
    for (uint32_t p = s; p < e; p++) {
        uint8_t tk = __ldg(f_kind + p);
        if (tk == TK_IDENT) {
            uint64_t h  = __ldg(f_val + p);
            uint32_t ln = __ldg(f_len + p);
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, f_src + __ldg(f_off + p), ln);
            if (sid < 0) return false;
            uint8_t sk = __ldg(&env.syms[sid].kind);
            if (sk == SYM_ENUMVAL || sk == SYM_TYPEDEF) continue;
            if (sk == SYM_FUNC && __ldg(&env.syms[sid].is_inline_asm) == 2 &&
                p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = __ldg(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
                continue;
            }
            return false;
        } else if (tk == TK_SIZEOF || tk == TK_ALIGNOF || tk == TK_BUILTIN_OFFSETOF ||
                   tk == TK_BUILTIN_TYPES_COMPAT || tk == TK_BUILTIN_CONSTANT_P) {
            if (p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = __ldg(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
            }
        } else if (tk == TK_STR || tk == TK_INC || tk == TK_DEC || tk == TK_ARROW || tk == TK_DOT ||
                   tk == TK_LBRACK || tk == TK_LBRACE || tk == TK_SEMI ||
                   (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool fast_may_be_const_range(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e)
{
    if (s >= e || e - s > 4096u) return false;
    // O(1) fast-accept for Linux cpu_feature_enabled / static_cpu_has expressions starting with `(__builtin_constant_p(`!
    if (s + 1 < e && (__ldg(f_kind + s) == TK_BUILTIN_CONSTANT_P ||
        (__ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + s + 1) == TK_BUILTIN_CONSTANT_P))) {
        return true;
    }
    while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }

    uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
    uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
    bool has_top_bin_amp = false;
    {
        int pd = 0, bd = 0, sd = 0, qd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                else if (tk == TK_AMP && p > s) {
                    uint8_t pk = __ldg(f_kind + p - 1);
                    if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                        pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                        if (!(p + 2 == e && __ldg(f_kind + p + 1) == TK_INT && __ldg(f_val + p + 1) != 0ULL)) {
                            has_top_bin_amp = true;
                        }
                    }
                }
            }
        }
    }

    if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
        return fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, qpos, true);
    }

    if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
        uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
        uint32_t seg_s = s;
        uint32_t p = (want == TK_LOR) ? first_lor : first_land;
        int pd = 0, bd = 0, sd = 0;
        while (true) {
            if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, seg_s, p, true)) {
                return true;
            }
            if (p >= e) return false;
            seg_s = p + 1; p = seg_s;
            while (p < e) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                p++;
            }
        }
    }

    if (has_top_bin_amp) {
        int pd = 0, bd = 0, sd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0 && tk == TK_AMP && p > s) {
                uint8_t pk = __ldg(f_kind + p - 1);
                if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                    pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                    if (!(p + 2 == e && __ldg(f_kind + p + 1) == TK_INT && __ldg(f_val + p + 1) != 0ULL)) {
                        if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, p + 1, e, true)) {
                            return true;
                        }
                    }
                }
            }
        }
    }

    return fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, e, false);
}

// Finds the functions whose parameters have to be constants, because an asm takes them with a constraint such as "i".
// They have to be inlined where the value is known. first: those with the asm. Then, once for each level of calls,
// those that pass a parameter on to one: static_key_false(key) { return arch_static_branch(key, false); }
__global__ void k_classify_const_params(
    TokenStreamSoA ts, TokenStreamSoA pch_ts, FuncJob* __restrict__ d_flat_raw, const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive, uint32_t bfs_alive, TuEnv* __restrict__ d_envs, bool first, uint32_t* __restrict__ d_found)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    const uint32_t jid = d_bfs_queue[idx];
    FuncJob& fj = d_flat_raw[jid];
    if (!(d_job_alive[jid] & 4u) || !(fj.func_flags & 128u) || !(fj.func_flags & 1u) || fj.tok_len > 512u) return;
    TuEnv& env = d_envs[fj.tu_id];
    if (fj.sym_id >= env.max_syms || fj.type_id >= env.max_types) return;
    SymRec& self = env.syms[fj.sym_id];
    if ((self.marks & SM_CONST_PARAM) || (first ? self.is_inline_asm != 1 : self.is_inline_asm != 0 && self.is_inline_asm != 1 && self.is_inline_asm != 4)) return;
    const bool in_pch = (fj.func_flags & 256u) && pch_ts.d_src;
    const TokenStreamSoA& t = in_pch ? pch_ts : ts;
    const uint32_t s = fj.body_start, e = fj.body_end;
    const uint32_t ms = env.types[fj.type_id].members_start, np = env.types[fj.type_id].members_count;
    // Is there a parameter in the parentheses that open at p? p moves to the closing one.
    auto takes_param = [&](uint32_t& p) {
        bool found = false;
        int depth = 0;
        for (; p <= e; p++) {
            const uint8_t k = __ldg(t.d_kind + p);
            if (k == TK_LPAREN) depth++;
            else if (k == TK_RPAREN) { if (--depth == 0) break; }
            else if (k == TK_IDENT && !found) {
                const uint64_t h = __ldg(t.d_val + p);
                for (uint32_t i = 0; i < np && ms + i < env.max_params; i++) found = found || (env.params[ms + i].name_len && env.params[ms + i].name_hash == h);
            }
        }
        return found;
    };
    bool needs = false;
    for (uint32_t p = s; p < e && !needs; p++) {
        const uint8_t k = __ldg(t.d_kind + p);
        if (first) { // a constraint for constants only, in front of its operand
            if (k != TK_STR || __ldg(t.d_kind + p + 1u) != TK_LPAREN) continue;
            const char* c = t.d_src + __ldg(t.d_off + p);
            bool constant = false, other = false;
            for (uint32_t i = 0; i < __ldg(t.d_len + p); i++) {
                const char x = c[i];
                if (x == 'i' || x == 'n' || x == 's' || x == 'e' || x == 'Z' || (x >= 'I' && x <= 'P')) constant = true;
                else if ((x >= 'a' && x <= 'z') || (x >= 'A' && x <= 'Z') || (x >= '0' && x <= '9')) other = true;
            }
            if (constant && !other) { p++; needs = takes_param(p); }
        } else if (k == TK_IDENT && __ldg(t.d_kind + p + 1u) == TK_LPAREN) {
            const int32_t callee = tu_find_sym_ro(env, t.d_src, env.sym_hash, __ldg(t.d_val + p), t.d_src + __ldg(t.d_off + p), __ldg(t.d_len + p));
            if (callee < 0 || (uint32_t)callee == fj.sym_id || env.syms[callee].kind != SYM_FUNC || !(*(volatile uint8_t*)&env.syms[callee].marks & SM_CONST_PARAM)) continue;
            uint32_t q = p + 1u; // calls in the arguments are looked at too
            needs = takes_param(q);
        }
    }
    if (!needs) return;
    self.is_inline_asm = 1;
    self.body_start = s | (in_pch ? 0x80000000u : 0u);
    self.body_end   = e;
    self.marks |= SM_CONST_PARAM;
    fj.func_flags |= 2u; // no copy of its own
    atomicAdd(d_found, 1u);
}

// Stage A1 (ZERO STACK): detects `is_inline_asm == 1` (TK_ASM) and trivial `is_inline_asm == 2`
// ONLY on functions that are ACTUALLY directly called somewhere in their TU (`d_job_alive[jid] & 4u`)!
__global__ void k_classify_trivial(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called -> inlining/const-folding can NEVER fire!
    FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) return;

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    uint32_t pch_body_bit = in_pch ? 0x80000000u : 0u;

    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint32_t tlen   = fj.tok_len;
    uint32_t decl_tid = fj.type_id;
    bool is_si = (fj.func_flags & 1u) != 0;

    // 1. Detect `is_inline_asm == 1` (small `static inline` containing `TK_ASM` that ACTUALLY needs inlining!)
    // Simple register/memory-only asm helpers (e.g. `readl`, `writel`, `__ffs`, `fls`) work 100% out-of-line
    // and avoid 58x re-parsing `gen_inline_asm` inside hot callers like `e1000_update_stats` & `arch_show_interrupts`!
    if (is_si && tlen <= 320u && decl_tid < env.max_types && env.types[decl_tid].members_count > 0) {
        uint32_t ms = env.types[decl_tid].members_start;
        uint32_t np = env.types[decl_tid].members_count;
        uint64_t phash[8];
        uint32_t nph = (np <= 8u) ? np : 8u;
        bool param_has_as = false;
        for (uint32_t pi = 0; pi < nph; pi++) {
            if (ms + pi < env.max_params) {
                phash[pi] = env.params[ms + pi].name_hash;
                uint32_t ptid = env.params[ms + pi].type_id;
                if (ptid < env.max_types) {
                    const TypeRec& pt = env.types[ptid];
                    if (pt.addr_space != 0 || (pt.kind == TY_PTR && pt.base < env.max_types && env.types[pt.base].addr_space != 0)) {
                        param_has_as = true;
                    }
                }
            } else {
                phash[pi] = 0ULL;
            }
        }
        bool has_asm = false, asm_uses_param = false, must_inline = param_has_as;
        for (uint32_t ap = body_s; ap <= body_e; ap++) {
            uint8_t ak = __ldg(f_kind + ap);
            if (ak == TK_BUILTIN_CONSTANT_P || ak == TK_IF) {
                must_inline = true;
            } else if (ak == TK_ASM) {
                has_asm = true;
                uint32_t q = ap + 1u;
                while (q <= body_e && __ldg(f_kind + q) != TK_LPAREN && __ldg(f_kind + q) != TK_SEMI) {
                    if (__ldg(f_kind + q) == TK_GOTO) must_inline = true;
                    q++;
                }
                if (q <= body_e && __ldg(f_kind + q) == TK_LPAREN) {
                    int pd = 1; q++;
                    int colon_cnt = 0;
                    while (q <= body_e && pd > 0) {
                        uint8_t qk = __ldg(f_kind + q);
                        if (qk == TK_LPAREN) pd++;
                        else if (qk == TK_RPAREN) pd--;
                        else if (qk == TK_COLON && pd == 1) colon_cnt++;
                        else if (qk == TK_STR && pd == 1 && !must_inline) {
                            uint32_t soff = __ldg(f_off + q);
                            uint32_t slen = __ldg(f_len + q);
                            const char* sp = f_src + soff;
                            if (colon_cnt == 0) {
                                // Asm template: check for %P/%c/%a/%n/%%gs/%%fs/.pushsection
                                for (uint32_t k = 0; k + 1u < slen; k++) {
                                    char c0 = sp[k], c1 = sp[k + 1u];
                                    if (c0 == '%' && (c1 == 'P' || c1 == 'c' || c1 == 'a' || c1 == 'n')) { must_inline = true; break; }
                                    if (c0 == '%' && c1 == '%' && k + 3u < slen &&
                                        ((sp[k + 2u] == 'g' && sp[k + 3u] == 's') || (sp[k + 2u] == 'f' && sp[k + 3u] == 's'))) {
                                        must_inline = true; break;
                                    }
                                    if (c0 == '.' && c1 == 'p' && k + 11u < slen && sp[k + 2u] == 'u' && sp[k + 3u] == 's' && sp[k + 4u] == 'h') {
                                        must_inline = true; break;
                                    }
                                }
                            } else if (colon_cnt == 1 || colon_cnt == 2) {
                                // Operand constraint string: check for immediate/port/symbol/const constraints
                                for (uint32_t k = 0; k < slen; k++) {
                                    char c = sp[k];
                                    if (c == 'i' || c == 'n' || c == 'e' || c == 's' ||
                                        c == 'I' || c == 'J' || c == 'K' || c == 'L' ||
                                        c == 'M' || c == 'N' || c == 'O' || c == 'p' ||
                                        c == 'X' || c == 'g' || c == 'Z') {
                                        must_inline = true; break;
                                    }
                                }
                            }
                        } else if (qk == TK_IDENT && !asm_uses_param) {
                            uint64_t qh = __ldg(f_val + q);
                            for (uint32_t pi = 0; pi < nph; pi++) {
                                if (phash[pi] != 0ULL && qh == phash[pi]) { asm_uses_param = true; break; }
                            }
                        }
                        q++;
                    }
                }
            }
        }
        if (has_asm && must_inline) {
            env.syms[sid].is_inline_asm = 1;
            env.syms[sid].body_start = body_s | pch_body_bit;
            env.syms[sid].body_end   = body_e;
            // Only suppress out-of-line emission when asm() references a parameter (may require constant "i" constraint!)
            if (asm_uses_param) fj.func_flags |= 2u;
            return;
        }
    }

    // 2. Trivial `is_inline_asm == 2`: `{ return INT / -INT / ~INT / !INT / ENUMVAL / (void*)0; }`
    if (tlen >= 4u && tlen <= 16u && __ldg(f_kind + body_s) == TK_LBRACE &&
        __ldg(f_kind + body_s + 1) == TK_RETURN && __ldg(f_kind + body_e - 1) == TK_SEMI) {
        uint32_t rs = body_s + 2, re = body_e - 1;
        while (re - rs >= 3u && re - rs <= 8u &&
               __ldg(f_kind + rs) == TK_LPAREN && __ldg(f_kind + re - 1) == TK_RPAREN) {
            int d = 0; bool enc = true;
            for (uint32_t p = rs; p < re - 1; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { rs++; re--; } else break;
        }
        if (re - rs == 1u) {
            uint8_t k0 = __ldg(f_kind + rs);
            if (k0 == TK_INT) {
                uint64_t uv = __ldg(f_val + rs);
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
                env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                return;
            }
            if (k0 == TK_IDENT) {
                int32_t esid = tu_find_sym_ro(env, ts.d_src, env.sym_hash,
                                              __ldg(f_val + rs), f_src + __ldg(f_off + rs), __ldg(f_len + rs));
                if (esid >= 0 && __ldg(&env.syms[esid].kind) == SYM_ENUMVAL) {
                    uint64_t uv = (uint64_t)env.syms[esid].val;
                    env.syms[sid].is_inline_asm = 2;
                    env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
                    env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                }
                return;
            }
        }
        if (re - rs == 2u && __ldg(f_kind + rs + 1) == TK_INT) {
            uint8_t uo = __ldg(f_kind + rs);
            uint64_t uv = __ldg(f_val + rs + 1);
            if (uo == TK_MINUS || uo == TK_TILDE || uo == TK_BANG) {
                uint64_t cv = (uo == TK_MINUS) ? (uint64_t)(-(int64_t)uv)
                            : ((uo == TK_TILDE) ? ~uv : ((uv == 0ULL) ? 1ULL : 0ULL));
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = (uint32_t)(cv & 0xFFFFFFFFULL);
                env.syms[sid].body_end   = (uint32_t)(cv >> 32);
                return;
            }
        }
        if (re - rs == 5u && __ldg(f_kind + rs) == TK_LPAREN && __ldg(f_kind + rs + 1) == TK_VOID &&
            __ldg(f_kind + rs + 2) == TK_STAR && __ldg(f_kind + rs + 3) == TK_RPAREN &&
            __ldg(f_kind + rs + 4) == TK_INT) {
            uint64_t uv = __ldg(f_val + rs + 4);
            env.syms[sid].is_inline_asm = 2;
            env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
            env.syms[sid].body_end   = (uint32_t)(uv >> 32);
            return;
        }
    }
}

struct PchClsMemo {
    uint32_t key_bs;   // fj.body_start + 1u (0 = empty)
    uint32_t key_be;   // fj.body_end
    uint32_t res_kind; // 0 = non-const, 2 = is_inline_asm == 2
    uint32_t val_lo;
    uint32_t val_hi;
    uint32_t pad;
};
static constexpr uint32_t PCH_CLS_MEMO_CAP = 16384u;

// Stage A2 (ZERO STACK): strictly filters directly-called `bfs_alive` using `fast_may_be_const_range`
// AND deduplicates identical PCH functions (`FJ_IN_PCH_TS`) across all TUs so each PCH helper is
// evaluated ONCE instead of 400x!
__global__ void k_classify_filter(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_const_cands,
    uint32_t* __restrict__ d_cand_slots,
    uint32_t* __restrict__ d_cand_cnt,
    PchClsMemo* __restrict__ d_pch_memo,
    uint32_t* __restrict__ d_pch_dups,
    uint32_t* __restrict__ d_pch_dup_slots,
    uint32_t* __restrict__ d_dup_cnt,
    uint32_t pass1_only_calls_inline2)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called anywhere in this TU!
    const FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) return;

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;

    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint32_t tlen   = fj.tok_len;
    if (tlen < 4u || __ldg(f_kind + body_s) != TK_LBRACE) return;

    uint8_t k1 = __ldg(f_kind + body_s + 1);
    bool is_ret_cand = (tlen <= 4096u && k1 == TK_RETURN && __ldg(f_kind + body_e - 1) == TK_SEMI);
    bool is_if_cand  = (!is_ret_cand && k1 == TK_IF && body_s + 2 < body_e && __ldg(f_kind + body_s + 2) == TK_LPAREN);
    if (!is_ret_cand && !is_if_cand) return;

    // Deduplicate identical PCH functions BEFORE running fast_may_be_const_range (400x less filter work!)
    uint32_t pch_slot = UINT32_MAX;
    if (in_pch && d_pch_memo) {
        uint32_t kbs = body_s + 1u;
        uint32_t slot = (body_s * 2654435761u) & (PCH_CLS_MEMO_CAP - 1u);
        bool claimed = false, dup = false;
        for (int pr = 0; pr < 64; pr++) {
            uint32_t cur = atomicCAS(&d_pch_memo[slot].key_bs, 0u, kbs);
            if (cur == 0u) {
                d_pch_memo[slot].key_be = body_e;
                claimed = true;
                break;
            }
            if (cur == kbs) {
                dup = true;
                break;
            }
            slot = (slot + 1u) & (PCH_CLS_MEMO_CAP - 1u);
        }
        if (dup) {
            uint32_t dpos = atomicAdd(d_dup_cnt, 1u);
            d_pch_dups[dpos]      = jid;
            d_pch_dup_slots[dpos] = slot;
            return;
        }
        if (claimed) pch_slot = slot;
    }

    bool accept = false;
    if (is_ret_cand) {
        uint32_t rs = body_s + 2, re = body_e - 1;
        if (!pass1_only_calls_inline2 ||
            range_calls_any_inline2(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, rs, re)) {
            accept = fast_may_be_const_range(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, rs, re);
        }
    } else {
        uint32_t lp = body_s + 2, rp = 0u;
        int pd = 1; uint32_t q = lp + 1;
        while (q < body_e && pd > 0) {
            uint8_t k = __ldg(f_kind + q);
            if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
            q++;
        }
        if (rp > lp + 1 && rp + 3 < body_e && __ldg(f_kind + rp + 1) == TK_RETURN) {
            uint32_t sp = rp + 2;
            while (sp < body_e && __ldg(f_kind + sp) != TK_SEMI) sp++;
            if (sp < body_e && sp > rp + 2 && sp - (rp + 2) <= 256u) {
                if (!pass1_only_calls_inline2 ||
                    range_calls_any_inline2(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, lp + 1, sp)) {
                    accept = fast_may_be_const_range(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, lp + 1, rp);
                }
            }
        }
    }
    if (!accept) return;

    uint32_t pos = atomicAdd(d_cand_cnt, 1u);
    d_const_cands[pos] = jid;
    d_cand_slots[pos]  = pch_slot;
}

// Match `(` <-> `)` and `[` <-> `]` for ONLY the deduplicated `d_const_cands` (~50-1000 funcs, ~0.03ms!)
// Enables O(1) paren peeling and O(1) sub-expression skipping inside `eval_const_cand_range`!
__global__ void k_match_cand_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_const_cands,
    uint32_t n_cands)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cands) return;
    const FuncJob fj = d_flat_raw[d_const_cands[idx]];
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
    uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start, be = fj.body_end;
    if (!match || bs >= be) return;
    // For huge `if (cond) return expr; ...` funcs (e.g. t=9606), only match through the end of the `if` condition + return stmt!
    uint32_t lim = be;
    if (be - bs > 4096u && __ldg(kinds + bs + 1) == TK_IF && bs + 2 < be && __ldg(kinds + bs + 2) == TK_LPAREN) {
        int pd = 1; uint32_t q = bs + 3;
        while (q < be && pd > 0) {
            uint8_t k = __ldg(kinds + q);
            if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) pd--;
            q++;
        }
        uint32_t sp = q;
        while (sp < be && __ldg(kinds + sp) != TK_SEMI && sp - q < 260u) sp++;
        if (sp < be) lim = sp;
    }
    uint32_t pstk[128], bstk[64];
    int psp = 0, bsp = 0;
    for (uint32_t p = bs; p <= lim; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_LPAREN) { if (psp < 128) pstk[psp] = p; psp++; }
        else if (k == TK_RPAREN && psp > 0) { psp--; if (psp < 128) { uint32_t lp = pstk[psp]; match[lp] = p; match[p] = lp; } }
        else if (k == TK_LBRACK) { if (bsp < 64) bstk[bsp] = p; bsp++; }
        else if (k == TK_RBRACK && bsp > 0) { bsp--; if (bsp < 64) { uint32_t lb = bstk[bsp]; match[lb] = p; match[p] = lb; } }
    }
}

// Fast zero-recursion integer/enum/inline2 arithmetic evaluator for `k_classify_const_eval`
// Kept __noinline__ so recursive `eval_const_cand_range` carries ZERO local array/spill frame!
// Returns: 1 = constant (out_val set), 0 = definitely non-const, -1 = complex (defer to general/ConstEval)
__device__ __noinline__ int cand_try_fast_arith(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src, const uint32_t* dm,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, int64_t& out_val)
{
    int64_t vst[32] = {};
    uint8_t ost[32] = {}; // 0 = '(', 201 = u+, 202 = u-, 203 = u~, 204 = u!, else binary TK_*
    int vsp = 0, osp = 0;
    bool expect_val = true;

    auto op_prec = [](uint8_t op) -> int {
        switch (op) {
            case 201: case 202: case 203: case 204: return 11;
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS: return 9;
            case TK_SHL:  case TK_SHR:   return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE: return 6;
            case TK_AMP:   return 5;
            case TK_CARET: return 4;
            case TK_PIPE:  return 3;
            case TK_LAND:  return 2;
            case TK_LOR:   return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        if (osp <= 0) return false;
        uint8_t op = ost[--osp];
        if (op >= 201u) {
            if (vsp < 1) return false;
            int64_t a = vst[vsp - 1];
            if (op == 202u) vst[vsp - 1] = -a;
            else if (op == 203u) vst[vsp - 1] = ~a;
            else if (op == 204u) vst[vsp - 1] = (a == 0) ? 1 : 0;
            return true;
        }
        if (vsp < 2) return false;
        int64_t b = vst[--vsp], a = vst[vsp - 1], r = 0;
        switch (op) {
            case TK_STAR:    r = a * b; break;
            case TK_SLASH:   r = b ? (a / b) : 0; break;
            case TK_PERCENT: r = b ? (a % b) : 0; break;
            case TK_PLUS:    r = a + b; break;
            case TK_MINUS:   r = a - b; break;
            case TK_SHL:     r = (int64_t)((uint64_t)a << (b & 63)); break;
            case TK_SHR:     r = a >> (b & 63); break;
            case TK_LT:      r = a < b; break;
            case TK_LE:      r = a <= b; break;
            case TK_GT:      r = a > b; break;
            case TK_GE:      r = a >= b; break;
            case TK_EQ:      r = a == b; break;
            case TK_NE:      r = a != b; break;
            case TK_AMP:     r = a & b; break;
            case TK_CARET:   r = a ^ b; break;
            case TK_PIPE:    r = a | b; break;
            case TK_LAND:    r = (a && b) ? 1 : 0; break;
            case TK_LOR:     r = (a || b) ? 1 : 0; break;
            default: return false;
        }
        vst[vsp - 1] = r;
        return true;
    };

    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(f_kind + p);
        if (expect_val) {
            if (k == TK_INT || k == TK_CHAR) {
                if (vsp >= 32) return -1;
                vst[vsp++] = (int64_t)__ldg(f_val + p);
                expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 32) return -1;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 32) return -1;
                ost[osp++] = (k == TK_PLUS) ? 201u : ((k == TK_MINUS) ? 202u : ((k == TK_TILDE) ? 203u : 204u));
            } else if (k == TK_IDENT) {
                int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash,
                                             __ldg(f_val + p), f_src + __ldg(f_off + p), __ldg(f_len + p));
                if (sid < 0) return 0; // local/param -> definitely non-const!
                uint8_t sk = __ldg(&env.syms[sid].kind);
                if (sk == SYM_ENUMVAL) {
                    if (vsp >= 32) return -1;
                    vst[vsp++] = env.syms[sid].val;
                    expect_val = false;
                } else if (sk == SYM_FUNC && __ldg(&env.syms[sid].is_inline_asm) == 2 &&
                           p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                    uint32_t rp = dm ? __ldg(dm + p + 1) : UINT32_MAX;
                    if (rp == UINT32_MAX || rp >= e) return -1;
                    if (vsp >= 32) return -1;
                    uint64_t cv = (uint64_t)env.syms[sid].body_start | ((uint64_t)env.syms[sid].body_end << 32);
                    vst[vsp++] = (int64_t)cv;
                    p = rp;
                    expect_val = false;
                } else if (sk == SYM_TYPEDEF) {
                    return -1; // type cast -> fallback
                } else {
                    return 0; // non-const var/func!
                }
            } else if (k == TK_STR || k == TK_INC || k == TK_DEC || k == TK_LBRACE) {
                return 0;
            } else {
                return -1; // sizeof, cast keyword, __builtin_*, etc.
            }
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return -1; }
                if (osp == 0) return -1;
                osp--;
            } else {
                int pr = op_prec(k);
                if (pr > 0) {
                    while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                        if (!apply_top()) return -1;
                    }
                    if (osp >= 32) return -1;
                    ost[osp++] = k;
                    expect_val = true;
                } else if (k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN ||
                           k == TK_INC || k == TK_DEC || k == TK_COMMA ||
                           (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                    return 0;
                } else {
                    return -1; // TK_QUEST, etc.
                }
            }
        }
    }
    if (expect_val) return -1;
    while (osp > 0) {
        if (ost[osp - 1] == 0u) return -1;
        if (!apply_top()) return -1;
    }
    if (vsp != 1) return -1;
    out_val = vst[0];
    return 1;
}

    // Rare fallback wrapper kept __noinline__ so recursive `eval_const_cand_range` never allocates a ConstEval frame!
__device__ __noinline__ bool cand_fallback_const_eval(
    const TokenStreamSoA& fts, TuEnv& env, uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    TokCursor rc{&fts, s, e, nullptr};
    ConstEval rev{rc, env, 0, nullptr};
    return rev.check_const_p_range(s, e, cdep, &out_val);
}

// Fast d_match-accelerated constant range evaluator (O(top-level tokens) instead of O(3720 * depth)!):
// Evaluates Linux `cpu_feature_enabled` / `DISABLED_MASK_BIT_SET` / `BUILD_BUG_ON_ZERO` in ~2us instead of 4.8ms!
__device__ bool eval_const_cand_range(
    const TokenStreamSoA& fts, const char* wave_src, TuEnv& env,
    uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    const uint8_t*  f_kind = fts.d_kind;
    const uint32_t* f_off  = fts.d_off;
    const uint32_t* f_len  = fts.d_len;
    const uint64_t* f_val  = fts.d_val;
    const char*     f_src  = fts.d_src;
    const uint32_t* dm     = fts.d_match;
    bool invert_res = false;

    while (true) {
        if (cdep > 48 || s >= e || e - s > 16384u) return false;

        // 1. O(1) peel outer matching parentheses using d_match!
        while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
            if (dm) {
                uint32_t m = __ldg(dm + s);
                if (m == e - 1) { s++; e--; continue; }
                break;
            }
            int d = 0; bool enc = true;
            for (uint32_t p = s; p < e - 1; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { s++; e--; } else break;
        }

        // 2. O(1) fast path for Linux `BUILD_BUG_ON_ZERO(e)` == `(int)sizeof(struct { int : (-!!(e)); })` == 0!
        if (dm && e - s >= 8u) {
            uint32_t ps = s, pe = e;
            if (__ldg(f_kind + ps) == TK_LPAREN && __ldg(f_kind + ps + 1) == TK_INT_KW &&
                __ldg(f_kind + ps + 2) == TK_RPAREN) {
                ps += 3;
                while (ps + 1 < pe && __ldg(f_kind + ps) == TK_LPAREN && __ldg(dm + ps) == pe - 1) { ps++; pe--; }
            }
            if (pe - ps >= 8u && __ldg(f_kind + ps) == TK_SIZEOF &&
                __ldg(f_kind + ps + 1) == TK_LPAREN && __ldg(dm + ps + 1) == pe - 1 &&
                __ldg(f_kind + ps + 2) == TK_STRUCT && __ldg(f_kind + ps + 3) == TK_LBRACE) {
                uint32_t rb = __ldg(dm + ps + 3);
                if (rb == pe - 2 && __ldg(f_kind + ps + 4) == TK_INT_KW &&
                    __ldg(f_kind + ps + 5) == TK_COLON && __ldg(f_kind + rb - 1) == TK_SEMI) {
                    out_val = invert_res ? 1 : 0;
                    return true;
                }
            }
        }

        // 3. O(1) fast path for `__builtin_constant_p(arg)`!
        if (dm && e - s >= 4u && __ldg(f_kind + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(f_kind + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            int64_t v = eval_const_cand_range(fts, wave_src, env, s + 2, e - 1, cdep + 1, dummy) ? 1 : 0;
            out_val = invert_res ? (v == 0 ? 1 : 0) : v;
            return true;
        }

        // 4. Single O(top-level tokens) scan for `?:`, `||`, `&&`, `&` using O(1) d_match jumps!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        bool has_top_amp = false;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                } else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                    else if (tk == TK_AMP && p > s) has_top_amp = true;
                }
            }
        }

        // 5. Top-level ternary `C ? T : F`: evaluate ONLY C, then tail-loop into the taken branch!
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0;
            if (!eval_const_cand_range(fts, wave_src, env, s, qpos, cdep + 1, cv)) return false;
            if (cv != 0) {
                if (qpos + 1 == cpos) { out_val = invert_res ? (cv == 0 ? 1 : 0) : cv; return true; }
                s = qpos + 1; e = cpos; cdep++; continue;
            }
            s = cpos + 1; cdep++; continue;
        }

        // 6. Top-level `||` or `&&` (O(top-level tokens) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
            uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? first_lor : first_land;
            bool all_const = true, all_pure = true;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (eval_const_cand_range(fts, wave_src, env, seg_s, p, cdep + 1, sv)) {
                    if (want == TK_LOR  && sv != 0 && all_pure) { out_val = invert_res ? 0 : 1; return true; }
                    if (want == TK_LAND && sv == 0 && all_pure) { out_val = invert_res ? 1 : 0; return true; }
                } else {
                    all_const = false;
                    if (all_pure) {
                        for (uint32_t q = seg_s; q < p; q++) {
                            uint8_t qk = __ldg(f_kind + q);
                            if (qk == TK_INC || qk == TK_DEC || qk == TK_ASM || qk == TK_LBRACE ||
                                (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                (qk == TK_IDENT && q + 1 < p && __ldg(f_kind + q + 1) == TK_LPAREN)) {
                                all_pure = false; break;
                            }
                        }
                    }
                    if (!all_pure) return false;
                }
                if (p >= e) {
                    if (!all_const) return false;
                    int64_t v = (want == TK_LOR) ? 0 : 1;
                    out_val = invert_res ? (v == 0 ? 1 : 0) : v;
                    return true;
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = __ldg(f_kind + p);
                    if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                    } else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }

        // 7. Leading `!` (tail-loop!)
        if (s + 1 < e && __ldg(f_kind + s) == TK_BANG) {
            invert_res = !invert_res;
            s++; cdep++; continue;
        }

        // 8. Out-of-line zero-recursion fast arithmetic path (keeps recursive frame tiny!)
        int64_t v = 0;
        int fast_r = cand_try_fast_arith(f_kind, f_off, f_len, f_val, f_src, dm, wave_src, env, s, e, v);
        if (fast_r == 1) { out_val = invert_res ? (v == 0 ? 1 : 0) : v; return true; }
        if (fast_r == 0 && !has_top_amp) return false;

        // 9. Rare out-of-line fallback to full ConstEval!
        if (!cand_fallback_const_eval(fts, env, s, e, cdep, v)) return false;
        out_val = invert_res ? (v == 0 ? 1 : 0) : v;
        return true;
    }
}

// Stage B (1-thread/block persistent workers on ONLY deduplicated candidates!):
__global__ void k_classify_const_eval(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_const_cands,
    const uint32_t* __restrict__ d_cand_slots,
    uint32_t n_cands,
    uint32_t* __restrict__ d_next_cand,
    TuEnv* __restrict__ d_envs,
    PchClsMemo* __restrict__ d_pch_memo,
    uint32_t* __restrict__ d_found_cnt,
    uint32_t* __restrict__ d_slow_trace = nullptr)
{
    while (true) {
        uint32_t idx = atomicAdd(d_next_cand, 1u);
        if (idx >= n_cands) break;
        uint32_t jid = d_const_cands[idx];
        const FuncJob& fj = d_flat_raw[jid];
        TuEnv& env = d_envs[fj.tu_id];
        uint32_t sid = fj.sym_id;
        if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) continue;

        uint64_t t0 = d_slow_trace ? clock64() : 0ULL;
        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        const TokenStreamSoA& fts = in_pch ? pch_ts : ts;
        uint32_t body_s = fj.body_start;
        uint32_t body_e = fj.body_end;
        uint32_t tlen   = fj.tok_len;

        uint32_t rs = UINT32_MAX, re = UINT32_MAX;
        if (tlen <= 4096u && __ldg(fts.d_kind + body_s + 1) == TK_RETURN && __ldg(fts.d_kind + body_e - 1) == TK_SEMI) {
            rs = body_s + 2; re = body_e - 1;
        } else if (__ldg(fts.d_kind + body_s + 1) == TK_IF && body_s + 2 < body_e && __ldg(fts.d_kind + body_s + 2) == TK_LPAREN) {
            uint32_t lp = body_s + 2;
            uint32_t rp = fts.d_match ? __ldg(fts.d_match + lp) : UINT32_MAX;
            if (rp == UINT32_MAX || rp >= body_e) {
                int pd = 1; uint32_t q = lp + 1;
                while (q < body_e && pd > 0) {
                    uint8_t k = __ldg(fts.d_kind + q);
                    if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
                    q++;
                }
            }
            if (rp != UINT32_MAX && rp > lp + 1 && rp + 3 < body_e && __ldg(fts.d_kind + rp + 1) == TK_RETURN) {
                int64_t cond_v = 0;
                if (eval_const_cand_range(fts, ts.d_src, env, lp + 1, rp, 0, cond_v) && cond_v != 0) {
                    uint32_t sp = rp + 2;
                    while (sp < body_e && __ldg(fts.d_kind + sp) != TK_SEMI) sp++;
                    if (sp < body_e && sp > rp + 2 && sp - (rp + 2) <= 256u) { rs = rp + 2; re = sp; }
                }
            }
        }
        if (rs != UINT32_MAX && rs < re) {
            int64_t cv = 0;
            if (eval_const_cand_range(fts, ts.d_src, env, rs, re, 0, cv)) {
                uint32_t vlo = (uint32_t)((uint64_t)cv & 0xFFFFFFFFULL);
                uint32_t vhi = (uint32_t)((uint64_t)cv >> 32);
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = vlo;
                env.syms[sid].body_end   = vhi;
                uint32_t slot = d_cand_slots[idx];
                if (slot != UINT32_MAX && d_pch_memo) {
                    d_pch_memo[slot].val_lo   = vlo;
                    d_pch_memo[slot].val_hi   = vhi;
                    d_pch_memo[slot].res_kind = 2u;
                }
                if (d_found_cnt) atomicAdd(d_found_cnt, 1u);
            }
        }
        if (d_slow_trace) {
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(d_slow_trace + 0, kclk)) {
                d_slow_trace[1] = fj.tu_id;
                d_slow_trace[2] = sid;
                d_slow_trace[3] = tlen;
            }
        }
    }
}

// Scatter deduplicated PCH const-eval results back to all duplicate TUs in ~0.01ms!
__global__ void k_classify_scatter_pch(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_pch_dups,
    const uint32_t* __restrict__ d_pch_dup_slots,
    uint32_t n_dups,
    const PchClsMemo* __restrict__ d_pch_memo,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dups) return;
    uint32_t slot = d_pch_dup_slots[idx];
    const PchClsMemo& m = d_pch_memo[slot];
    if (m.res_kind != 2u) return;
    const FuncJob& fj = d_flat_raw[d_pch_dups[idx]];
    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid < env.max_syms && env.syms[sid].is_inline_asm == 0) {
        env.syms[sid].is_inline_asm = 2;
        env.syms[sid].body_start    = m.val_lo;
        env.syms[sid].body_end      = m.val_hi;
    }
}

// Stage C (ZERO STACK, NO ConstEval, KERNEL-ONLY!): detects `is_inline_asm == 4` on ONLY directly-called live funcs!
__global__ void k_classify_inline4(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called!
    const FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;
    uint32_t tlen = fj.tok_len;
    if (tlen > 1024u) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    uint32_t decl_tid = fj.type_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0 || decl_tid >= env.max_types) return;
    const TypeRec& dt = env.types[decl_tid];
    if (dt.kind != TY_FUNC || dt.is_variadic || ty_is_agg(env.types[dt.base]) ||
        dt.members_count == 0 || dt.members_count > 8) return;

    uint32_t ms = dt.members_start;
    uint32_t np = dt.members_count;
    uint64_t phash[8];
    for (uint32_t pi = 0; pi < np; pi++) {
        if (ms + pi >= env.max_params || ty_is_agg(env.types[env.params[ms + pi].type_id])) return;
        phash[pi] = env.params[ms + pi].name_hash;
    }

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    uint32_t pch_body_bit = in_pch ? 0x80000000u : 0u;
    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint64_t self_h = env.syms[sid].name_hash;
    uint32_t if_param_mask = 0u;
    bool needs_inline4 = false; // ONLY inline as i4 when body actually has asm / i1 call / guard!

    auto has_sub = [](const char* s, uint32_t n, const char* sub, uint32_t m) -> bool {
        if (m > n) return false;
        for (uint32_t i = 0; i + m <= n; i++) {
            bool ok = true;
            for (uint32_t j = 0; j < m; j++) { if (s[i + j] != sub[j]) { ok = false; break; } }
            if (ok) return true;
        }
        return false;
    };

    for (uint32_t bp = body_s; bp <= body_e; bp++) {
        uint8_t bk = __ldg(f_kind + bp);
        if ((bk == TK_IF || bk == TK_SWITCH) && bp + 1 <= body_e && __ldg(f_kind + bp + 1) == TK_LPAREN) {
            int pd = 1; uint32_t q = bp + 2;
            while (q <= body_e && pd > 0) {
                uint8_t qk = __ldg(f_kind + q);
                if (qk == TK_LPAREN) pd++;
                else if (qk == TK_RPAREN) pd--;
                else if (qk == TK_BUILTIN_CONSTANT_P) if_param_mask = 0xFFu;
                else if (qk == TK_IDENT) {
                    uint64_t qh = __ldg(f_val + q);
                    for (uint32_t pi = 0; pi < np; pi++) {
                        if (phash[pi] != 0 && qh == phash[pi]) { if_param_mask |= (1u << pi); break; }
                    }
                }
                q++;
            }
        } else if (bk == TK_ASM) {
            needs_inline4 = true;
        } else if (bk == TK_GOTO || bk == TK_STATIC ||
                   bk == TK_WHILE || bk == TK_FOR || bk == TK_DO) {
            return;
        } else if (bk == TK_IDENT) {
            uint64_t bh = __ldg(f_val + bp);
            if (bh == self_h) return;
            // For `static inline`, only inline as i4 if it calls an i1 asm helper or a compiletime-assert/bug/overflow/ia32 guard!
            if (!needs_inline4 && bp + 1u <= body_e && __ldg(f_kind + bp + 1u) == TK_LPAREN) {
                uint32_t nl = __ldg(f_len + bp);
                const char* nm = f_src + __ldg(f_off + bp);
                if (has_sub(nm, nl, "assert", 6) || has_sub(nm, nl, "BUG", 3) ||
                    has_sub(nm, nl, "bad_", 4) || has_sub(nm, nl, "overflow", 8) ||
                    has_sub(nm, nl, "panic", 5) || has_sub(nm, nl, "ia32", 4) ||
                    has_sub(nm, nl, "compat", 6) || has_sub(nm, nl, "fortify", 7) ||
                    has_sub(nm, nl, "invalid", 7) || has_sub(nm, nl, "unsup", 5) ||
                    has_sub(nm, nl, "fxsr", 4) || has_sub(nm, nl, "xstate", 6) ||
                    has_sub(nm, nl, "32bit", 5)) {
                    needs_inline4 = true;
                } else {
                    int32_t csid = tu_find_sym_ro(env, f_src, env.sym_hash, bh, nm, nl);
                    if (csid >= 0 && env.syms[csid].is_inline_asm == 1) needs_inline4 = true;
                }
            }
        }
    }
    if (if_param_mask != 0u && needs_inline4) {
        env.syms[sid].is_inline_asm = 4;
        env.syms[sid].body_start = body_s | pch_body_bit;
        env.syms[sid].body_end   = body_e;
        env.syms[sid].val        = (int64_t)if_param_mask;
    }
}

// ============================================================
// GPU-Parallel Dead `static inline` Function Elimination (BFS)
// ============================================================
// Zero-stack inline function-only hash lookup (raw pointers -> STACK: 0!):
// Skips d_src string fetches for 98% of tokens (locals, typedefs, enums, vars, already-alive calls)!
__global__ void k_reach_expand_block(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    FuncJob* __restrict__ d_flat_raw,
    TuEnv* __restrict__ d_envs,
    const uint32_t* __restrict__ d_sym_to_job,
    uint32_t max_syms_tu,
    const uint32_t* __restrict__ d_front_curr,
    uint32_t front_cnt,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail,
    uint32_t* __restrict__ d_def_claimed,
    uint32_t* __restrict__ d_live_def_idx,
    uint32_t* __restrict__ d_live_def_cnt,
    uint32_t max_deferred)
{
    uint32_t b = blockIdx.x;
    if (b >= front_cnt) return;
    uint32_t jid = d_front_curr[b];
    const FuncJob fj = d_flat_raw[jid];
    if (fj.body_start + threadIdx.x > fj.body_end) return;

    uint32_t tu_id = fj.tu_id;
    const TuEnv& env = d_envs[tu_id];
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    const uint32_t* my_s2j = d_sym_to_job + (size_t)tu_id * max_syms_tu;
    uint32_t nsyms = (env.num_syms <= max_syms_tu) ? env.num_syms : max_syms_tu;
    const int32_t* sym_hash = env.sym_hash;
    const SymRec*  syms     = env.syms;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;

    // Lazy Phase 3B-Func self-claim: every BFS-alive function claims its DeferredFuncDecl (or syncs on-demand tid)!
    if (threadIdx.x == 0u && fj.sym_id < nsyms) {
        const SymRec& self_s = syms[fj.sym_id];
        if (self_s.type_id == UINT32_MAX && self_s.kind == SYM_FUNC && d_def_claimed) {
            uint32_t didx = (uint32_t)self_s.val;
            if (didx < max_deferred) {
                uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                if ((__ldg(d_def_claimed + w) & bit) == 0u &&
                    (atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                    uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                    if (pos < max_deferred) d_live_def_idx[pos] = didx;
                }
            }
        } else if (fj.type_id == 0u && self_s.type_id != UINT32_MAX) {
            d_flat_raw[jid].type_id = self_s.type_id;
        }
    }

    for (uint32_t p = bs + threadIdx.x; p <= be; p += blockDim.x) {
        uint8_t tk = __ldg(f_kind + p);
        uint64_t h = 0ULL;
        uint32_t len = 0u;
        const char* tname = nullptr;
        bool is_builtin_fn = false;
        if (tk == TK_IDENT) {
            if (p > bs) {
                uint8_t prev = __ldg(f_kind + p - 1);
                if (prev == TK_DOT || prev == TK_ARROW) continue;
            }
            h   = __ldg(f_val + p);
            len = __ldg(f_len + p);
        } else if (tk == TK_BUILTIN_MEMCPY || tk == TK_BUILTIN_MEMSET ||
                   tk == TK_BUILTIN_MEMMOVE || tk == TK_BUILTIN_MEMCMP || tk == TK_BUILTIN_STRLEN) {
            // ParseIR lowers __builtin_mem*/str* via tu_find_sym("memcpy"/etc.) -> claim its deferred signature!
            static constexpr uint64_t H_MEMCPY  = decl_fnv1a_cstr("memcpy");
            static constexpr uint64_t H_MEMSET  = decl_fnv1a_cstr("memset");
            static constexpr uint64_t H_MEMMOVE = decl_fnv1a_cstr("memmove");
            static constexpr uint64_t H_MEMCMP  = decl_fnv1a_cstr("memcmp");
            static constexpr uint64_t H_STRLEN  = decl_fnv1a_cstr("strlen");
            h     = (tk == TK_BUILTIN_MEMCPY) ? H_MEMCPY : (tk == TK_BUILTIN_MEMSET) ? H_MEMSET :
                    (tk == TK_BUILTIN_MEMMOVE) ? H_MEMMOVE : (tk == TK_BUILTIN_MEMCMP) ? H_MEMCMP : H_STRLEN;
            len   = (tk == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
            tname = (tk == TK_BUILTIN_MEMCPY) ? "memcpy" : (tk == TK_BUILTIN_MEMSET) ? "memset" :
                    (tk == TK_BUILTIN_MEMMOVE) ? "memmove" : (tk == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
            is_builtin_fn = true;
        } else {
            continue;
        }
        int32_t cur  = __ldg(sym_hash + (uint32_t)(h & (TU_SYM_HASH_CAP - 1u)));
        int steps = 0;
        while (cur >= 0 && (uint32_t)cur < nsyms && steps++ < 4096) {
            const SymRec& s = syms[cur];
            if (s.name_hash == h && s.name_len == len) {
                uint32_t tjid = __ldg(my_s2j + cur);
                bool is_def_proto = (tjid == UINT32_MAX) && (s.kind == SYM_FUNC) && (s.type_id == UINT32_MAX) && (d_def_claimed != nullptr);
                if (tjid != UINT32_MAX || is_def_proto) {
                    bool is_direct_call = is_builtin_fn || (p + 1 <= be && __ldg(f_kind + p + 1) == TK_LPAREN);
                    if (tjid != UINT32_MAX && is_direct_call && (d_job_alive[tjid] & 5u) == 5u) break;
                    if (is_def_proto) {
                        uint32_t didx = (uint32_t)s.val;
                        if (didx < max_deferred && (__ldg(d_def_claimed + (didx >> 5)) & (1u << (didx & 31u))) != 0u) break;
                    }
                    const char* sname = tu_str_ptr(env, ts.d_src, s.name_off);
                    const char* cmp_t = is_builtin_fn ? tname : (f_src + __ldg(f_off + p));
                    if (dev_streq(sname, len, cmp_t, len)) {
                        if (tjid != UINT32_MAX) {
                            if (is_direct_call) {
                                if ((d_job_alive[tjid] & 4u) == 0u) atomicOr(&d_job_alive[tjid], 4u);
                            } else {
                                if (env.syms[cur].is_referenced == 0) {
                                    d_envs[tu_id].syms[cur].is_referenced = 1;
                                }
                            }
                            if ((d_job_alive[tjid] & 1u) == 0u && (atomicOr(&d_job_alive[tjid], 1u) & 1u) == 0u) {
                                uint32_t pos = atomicAdd(d_q_tail, 1u);
                                d_bfs_queue[pos] = tjid;
                            }
                        } else {
                            uint32_t didx = (uint32_t)s.val;
                            if (didx < max_deferred) {
                                uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                                if ((atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                                    uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                                    if (pos < max_deferred) d_live_def_idx[pos] = didx;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            cur = s.next_hash;
        }
    }
}

__global__ void k_reach_prune_and_count(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_raw_tu_off,
    const uint32_t* __restrict__ d_raw_tu_cnt,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_live_tu_cnt)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t rs  = d_raw_tu_off[tu];
    uint32_t rc  = d_raw_tu_cnt[tu];
    TuEnv& env   = d_envs[tu];
    __shared__ uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = tid; i < rc; i += 256u) {
        uint32_t jid = rs + i;
        uint32_t alive = d_job_alive[jid];
        uint32_t sid = d_flat_raw[jid].sym_id;
        if (alive & 1u) {
            bool is_inline_only = ((d_flat_raw[jid].func_flags & 2u) != 0) && (env.syms[sid].is_referenced == 0);
            if (!is_inline_only) {
                d_job_alive[jid] = 2u; // mark standalone live for zero-env coalesced compaction!
                local++;
            } else {
                env.syms[sid].linkage = LINK_LOCAL;
                env.syms[sid].is_defined = 0;
            }
        } else {
            env.syms[sid].linkage = LINK_LOCAL;
            env.syms[sid].is_defined = 0;
        }
    }
    // Warp-shuffle reduce before block atomicAdd
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xFFFFFFFFu, local, off);
    if ((tid & 31u) == 0u && local > 0u) atomicAdd(&s_cnt, local);
    __syncthreads();
    if (tid == 0u) d_live_tu_cnt[tu] = s_cnt;
}

// 256-Thread Block-Parallel Order-Preserving Compaction (replaces 1-thread/TU serial loop!)
// Reads ONLY coalesced d_job_alive[rs+i] == 2u (zero d_envs random accesses -> 40x faster!)
__global__ void k_reach_compact_live(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_raw_tu_off,
    const uint32_t* __restrict__ d_raw_tu_cnt,
    const uint32_t* __restrict__ d_live_tu_off,
    const uint32_t* __restrict__ d_live_tu_cnt,
    uint32_t num_tus,
    const uint32_t* __restrict__ d_job_alive,
    TuDesc* __restrict__ d_tus,
    FuncJob* __restrict__ d_live_jobs,
    uint32_t* __restrict__ d_sort_keys,
    uint32_t* __restrict__ d_sort_vals)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;

    uint32_t rs = d_raw_tu_off[tu];
    uint32_t rc = d_raw_tu_cnt[tu];
    uint32_t dst_cur = d_live_tu_off[tu];
    uint32_t lcnt    = d_live_tu_cnt[tu];
    if (tid == 0u) {
        d_tus[tu].func_start = dst_cur;
        d_tus[tu].func_count = lcnt;
    }
    if (lcnt == 0u) return;

    __shared__ uint32_t s_warp[8];
    for (uint32_t base = 0u; base < rc; base += 256u) {
        uint32_t i = base + tid;
        bool keep = (i < rc) && (__ldg(d_job_alive + rs + i) == 2u);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        uint32_t lane_off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
        if (lane == 31u) s_warp[wid] = (uint32_t)__popc(mask);
        __syncthreads();
        if (wid == 0u) {
            uint32_t wv = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                if (lane >= (uint32_t)off) wv += n;
            }
            if (lane < 8u) s_warp[lane] = wv;
        }
        __syncthreads();
        uint32_t w_off = (wid > 0u) ? s_warp[wid - 1u] : 0u;
        uint32_t chunk_tot = s_warp[7];
        if (keep) {
            uint32_t dst = dst_cur + w_off + lane_off;
            FuncJob fj = d_flat_raw[rs + i];
            d_live_jobs[dst] = fj;
            d_sort_keys[dst] = fj.tok_len;
            d_sort_vals[dst] = dst;
        }
        dst_cur += chunk_tot;
        __syncthreads();
    }
}

// ============================================================
// Cross-TU GPU Identical-Function Deduplication (GPU ICF — PCH + Non-PCH static inline!)
// ============================================================
struct IcfHtEntry {
    uint64_t key_lo; // 0 = empty (always OR'd with 1ULL for non-PCH, or (bs+1)<<32 for PCH)
    uint64_t key_hi; // bit 63 = 1 for PCH, 0 for non-PCH
    uint32_t canon_jid;
    uint32_t pad;
};
static constexpr uint32_t ICF_HT_CAP = 131072u; // power of 2 (3 MB in VRAM)

__device__ __forceinline__ void icf_mix(uint64_t& h0, uint64_t& h1, uint64_t v) {
    h0 ^= v;
    h0 *= 1099511628211ULL;
    h1 ^= (v + 0x9e3779b97f4a7c15ULL);
    h1 = (h1 ^ (h1 >> 30)) * 0xbf58476d1ce4e5b9ULL;
}

__device__ inline bool icf_hash_type_deep(
    const TuEnv& env, uint32_t tid, int depth, uint64_t& h0, uint64_t& h1)
{
    if (tid >= env.max_types || depth > 2) return false;
    const TypeRec& t = env.types[tid];
    uint64_t meta = ((uint64_t)t.kind) | ((uint64_t)t.is_unsigned << 8) |
                    ((uint64_t)t.addr_space << 16) | ((uint64_t)t.is_variadic << 24) |
                    ((uint64_t)t.size << 32);
    icf_mix(h0, h1, meta);
    icf_mix(h0, h1, ((uint64_t)t.align << 32) | (uint64_t)t.members_count);
    if (t.kind == TY_PTR) {
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1);
    }
    if (t.kind == TY_ARRAY) {
        icf_mix(h0, h1, (uint64_t)t.array_len ^ 0xA11AULL);
        return icf_hash_type_deep(env, t.base, depth + 1, h0, h1);
    }
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        if (t.members_count > 48u || t.size == 0u) return false;
        if (t.members_start + t.members_count > env.max_fields) return false;
        for (uint32_t i = 0; i < t.members_count; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            icf_mix(h0, h1, f.name_hash);
            uint64_t fm = ((uint64_t)f.offset) | ((uint64_t)f.bit_offset << 32) | ((uint64_t)f.bit_width << 48);
            icf_mix(h0, h1, fm);
            if (!icf_hash_type_deep(env, f.type_id, depth + 1, h0, h1)) return false;
        }
        return true;
    }
    if (t.kind == TY_FUNC) return false;
    return true;
}

__device__ inline bool icf_hash_func_sig(const TuEnv& env, uint32_t ftid, uint64_t& h0, uint64_t& h1) {
    if (ftid >= env.max_types) return false;
    const TypeRec& ft = env.types[ftid];
    if (ft.kind != TY_FUNC || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;
    icf_mix(h0, h1, ((uint64_t)ft.is_variadic << 16) | (uint64_t)ft.members_count | 0xF0C00000ULL);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1)) return false;
    for (uint32_t i = 0; i < ft.members_count; i++) {
        if (!icf_hash_type_deep(env, env.params[ft.members_start + i].type_id, 0, h0, h1)) return false;
    }
    return true;
}

__device__ inline bool icf_compute_key(
    const TokenStreamSoA& ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob& fj,
    uint64_t& out_lo,
    uint64_t& out_hi,
    bool& out_is_pch)
{
    const TuEnv& env = d_envs[fj.tu_id];
    int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
    uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;

    // Case 1: PCH-resident function (`FJ_IN_PCH_TS`) -> O(1) exact token-range key (up to 4096 toks)!
    if ((fj.func_flags & 256u) != 0u) {
        if (pid < 0 || fj.sym_id >= pch_ns || fj.tok_len > 4096u) return false;
        out_lo = ((uint64_t)(fj.body_start + 1u) << 32) | ((uint64_t)fj.body_end ^ ((uint64_t)(uint32_t)pid * 0x9e3779b1u));
        out_hi = ((uint64_t)(uint32_t)pid) | ((uint64_t)env.compile_flags << 16) | (1ULL << 63);
        out_is_pch = true;
        return true;
    }

    // Case 2: Non-PCH `static inline` function -> 128-bit deep signature + token + symbol fingerprint!
    // Supports post-PCH external/static function calls & global variables via zero-copy code + reloc remapping!
    if (!(fj.func_flags & 1u) || fj.tok_len < 4u || fj.tok_len > 2048u) return false;
    if (fj.type_id >= env.max_types) return false;
    const TypeRec& ft = env.types[fj.type_id];
    if (ft.kind != TY_FUNC || ft.is_variadic || ft.members_count > 12u) return false;
    if (ft.members_start + ft.members_count > env.max_params) return false;

    uint64_t h0 = 14695981039346656037ULL;
    uint64_t h1 = 0x243f6a8885a308d3ULL;
    icf_mix(h0, h1, (uint64_t)(uint32_t)(pid + 2));
    icf_mix(h0, h1, (uint64_t)env.compile_flags);
    icf_mix(h0, h1, (uint64_t)fj.tok_len);
    if (!icf_hash_type_deep(env, ft.base, 0, h0, h1)) return false;

    uint64_t phash[12];
    uint32_t np = ft.members_count;
    for (uint32_t i = 0; i < np; i++) {
        const FuncParamRec& pr = env.params[ft.members_start + i];
        phash[i] = pr.name_hash;
        icf_mix(h0, h1, pr.name_hash);
        if (!icf_hash_type_deep(env, pr.type_id, 0, h0, h1)) return false;
    }

    uint32_t bs = fj.body_start, be = fj.body_end;
    uint8_t prev_k = 0;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_ASM || k == TK_STATIC || k == TK_STR ||
            k == TK_ENUM || k == TK_TYPEOF || k == TK_GENERIC) {
            return false;
        }
        if (k == TK_STRUCT || k == TK_UNION) {
            if (p + 1u <= be && __ldg(ts.d_kind + p + 1u) == TK_IDENT &&
                !(p + 2u <= be && __ldg(ts.d_kind + p + 2u) == TK_LBRACE)) {
                uint32_t toff = __ldg(ts.d_off + p + 1u), tlen = __ldg(ts.d_len + p + 1u);
                uint64_t th = __ldg(ts.d_val + p + 1u);
                int32_t tsid = tu_find_sym_ro(env, ts.d_src, env.tag_hash, th, ts.d_src + toff, tlen);
                if (tsid < 0) return false;
                icf_mix(h0, h1, ((uint64_t)k << 56) ^ th);
                if (!icf_hash_type_deep(env, env.syms[tsid].type_id, 0, h0, h1)) return false;
                p++;
                prev_k = TK_IDENT;
                continue;
            }
            return false;
        }
        uint64_t tv = (k == TK_INT || k == TK_CHAR || k == TK_IDENT) ? __ldg(ts.d_val + p) : 0ULL;
        icf_mix(h0, h1, ((uint64_t)k << 56) ^ tv);
        if (k == TK_FLOAT) {
            uint32_t off = __ldg(ts.d_off + p), len = __ldg(ts.d_len + p);
            icf_mix(h0, h1, fnv1a_hash(ts.d_src + off, len));
        } else if (k == TK_IDENT && prev_k != TK_DOT && prev_k != TK_ARROW) {
            bool is_param = false;
            for (uint32_t i = 0; i < np; i++) {
                if (phash[i] == tv && tv != 0ULL) { is_param = true; break; }
            }
            if (!is_param) {
                uint32_t off = __ldg(ts.d_off + p), len = __ldg(ts.d_len + p);
                int32_t sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, tv, ts.d_src + off, len);
                if (sid >= 0) {
                    const SymRec& sr = env.syms[sid];
                    if ((uint32_t)sid < pch_ns) {
                        icf_mix(h0, h1, ((uint64_t)sid << 8) | (uint64_t)sr.is_inline_asm | ((uint64_t)sr.kind << 4));
                        if (sr.kind == SYM_ENUMVAL) icf_mix(h0, h1, (uint64_t)sr.val);
                        else if (sr.is_inline_asm == 2) icf_mix(h0, h1, ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start);
                    } else {
                        if (sr.kind == SYM_ENUMVAL) {
                            icf_mix(h0, h1, (uint64_t)sr.val ^ 0xE11EULL);
                        } else if (sr.kind == SYM_TYPEDEF) {
                            if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1)) return false;
                        } else if (sr.kind == SYM_FUNC) {
                            if (sr.is_inline_asm == 1 || sr.is_inline_asm == 4) return false;
                            uint64_t fmeta = ((uint64_t)sr.is_inline_asm << 16) | ((uint64_t)sr.linkage << 8) |
                                             ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xF1000000ULL | ((uint64_t)(sr.marks & SM_NORETURN) << 32);
                            icf_mix(h0, h1, fmeta);
                            icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                            if (sr.is_inline_asm == 2) {
                                icf_mix(h0, h1, ((uint64_t)sr.body_end << 32) | (uint64_t)sr.body_start);
                            }
                            if (sr.is_inline_asm != 3) {
                                if (!icf_hash_func_sig(env, sr.type_id, h0, h1)) return false;
                            }
                        } else if (sr.kind == SYM_VAR) {
                            if (sr.type_id >= env.max_types || env.types[sr.type_id].addr_space != 0) return false;
                            uint64_t vmeta = ((uint64_t)sr.linkage << 8) |
                                             ((sr.is_defined && sr.section != SEC_UNDEF) ? 1ULL : 0ULL) | 0xB1000000ULL;
                            icf_mix(h0, h1, vmeta);
                            icf_mix(h0, h1, sr.name_hash ^ ((uint64_t)sr.name_len << 48));
                            if (!icf_hash_type_deep(env, sr.type_id, 0, h0, h1)) return false;
                        } else {
                            return false;
                        }
                    }
                }
            }
        }
        prev_k = k;
    }

    out_lo = h0 | 1ULL;
    out_hi = h1 & ~(1ULL << 63);
    out_is_pch = false;
    return true;
}

__global__ void k_icf_claim(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    IcfHtEntry* __restrict__ d_ht,
    uint64_t* __restrict__ d_job_keys) // [2 * jid] = key_lo, [2 * jid + 1] = key_hi (0 = ineligible)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint64_t klo = 0ULL, khi = 0ULL;
    bool is_pch = false;
    const FuncJob fj = d_jobs[jid];
    if (!(fj.func_flags & (1u | 256u)) ||
        !icf_compute_key(ts, d_envs, d_pch_envs, d_tu_pch_id, fj, klo, khi, is_pch)) {
        d_job_keys[jid * 2u] = 0ULL;
        return;
    }
    d_job_keys[jid * 2u]      = klo;
    d_job_keys[jid * 2u + 1u] = khi;

    uint32_t slot = (uint32_t)((klo ^ (klo >> 32) ^ khi) & (ICF_HT_CAP - 1u));
    for (int pr = 0; pr < 32; pr++) {
        uint64_t prev = (uint64_t)atomicCAS((unsigned long long*)&d_ht[slot].key_lo, 0ULL, (unsigned long long)klo);
        if (prev == 0ULL) {
            d_ht[slot].key_hi    = khi;
            d_ht[slot].canon_jid = jid;
            // ONLY 1 winning thread per unique PCH body checks for TK_ASM/TK_STR/TK_STATIC!
            // (C `goto` is 100% intra-function and safe to deduplicate!)
            uint32_t bad_pch = 0u;
            if (is_pch && pch_ts.d_kind != nullptr) {
                uint32_t bs = fj.body_start, be = fj.body_end;
                for (uint32_t p = bs; p <= be; p++) {
                    uint8_t k = __ldg(pch_ts.d_kind + p);
                    if (k == TK_ASM || k == TK_STR || k == TK_STATIC) { bad_pch = 1u; break; }
                }
            }
            d_ht[slot].pad = bad_pch;
            return;
        }
        if (prev == klo) return; // someone already claimed this key_lo; Pass 2 verifies key_hi!
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

__global__ void k_icf_assign(
    FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    const IcfHtEntry* __restrict__ d_ht,
    const uint64_t* __restrict__ d_job_keys,
    uint32_t* __restrict__ d_job_par_id,
    uint32_t* __restrict__ d_icf_canon,
    uint8_t* __restrict__ d_icf_has_dup,
    uint32_t* __restrict__ d_icf_stats) // [0]=pch_dups, [1]=nonpch_dups, [2]=fb_cnt
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    d_icf_canon[jid] = UINT32_MAX;
    uint64_t klo = d_job_keys[jid * 2u];
    if (klo == 0ULL) return;
    uint64_t khi = d_job_keys[jid * 2u + 1u];

    uint32_t slot = (uint32_t)((klo ^ (klo >> 32) ^ khi) & (ICF_HT_CAP - 1u));
    for (int pr = 0; pr < 32; pr++) {
        uint64_t hlo = d_ht[slot].key_lo;
        if (hlo == 0ULL) return;
        if (hlo == klo && d_ht[slot].key_hi == khi) {
            if (d_ht[slot].pad != 0u) return; // PCH body has TK_ASM/TK_STR/TK_STATIC -> skip ICF!
            uint32_t cid = d_ht[slot].canon_jid;
            if (cid != jid && cid < total_funcs) {
                d_icf_canon[jid] = cid;
                d_jobs[jid].func_flags |= 512u; // FJ_ICF_DUP
                d_job_par_id[jid] = 0xFFFFFFFDu;
                d_icf_has_dup[cid] = 1u;
                atomicAdd(&d_icf_stats[(khi >> 63) ? 0u : 1u], 1u);
            }
            return;
        }
        slot = (slot + 1u) & (ICF_HT_CAP - 1u);
    }
}

__global__ void k_icf_verify_canons(
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint8_t* __restrict__ d_icf_has_dup,
    uint8_t* __restrict__ d_icf_ok,
    uint32_t total_funcs)
{
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t cid = wid; cid < total_funcs; cid += stride) {
        if (!d_icf_has_dup[cid]) continue;
        const FuncJob& fj = d_jobs[cid];
        const TuEnv& env = d_envs[fj.tu_id];
        int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
        uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
        const IrFuncMeta fm = d_meta[cid];
        uint32_t bad = (fj.error_code != 0 || fm.ir_len == 0u) ? 1u : 0u;
        uint32_t remap = 0u;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = lane; k < fm.ir_len && !bad; k += 32u) {
            const IrOp o = ops[k];
            if (o.op == IR_INLINE_ASM || o.op == IR_CLABEL || o.op == IR_ASM_BARRIER) {
                bad = 1u;
            } else if (o.op == IR_LEA_RIP_RELOC) {
                if (o.r2 != REL_SYM) {
                    bad = 1u; // rodata / data / bss offset is TU-local!
                } else {
                    uint32_t sid = (uint32_t)o.imm;
                    if (sid >= env.num_syms) bad = 1u;
                    else if (sid >= pch_ns) remap = 1u;
                }
            } else if (ir_refs_sym(o.op, o.r2)) {
                uint32_t sid = (uint32_t)o.imm;
                if (sid >= env.num_syms) bad = 1u;
                else if (sid >= pch_ns) remap = 1u;
            }
        }
        bool any_bad   = (__ballot_sync(0xFFFFFFFFu, bad != 0u) != 0u);
        bool any_remap = (__ballot_sync(0xFFFFFFFFu, remap != 0u) != 0u);
        if (lane == 0u) d_icf_ok[cid] = any_bad ? 0u : (any_remap ? 2u : 1u);
    }
}

#include "gpu_ir_flow.hpp"

__global__ void k_icf_resolve_dups(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    uint32_t* __restrict__ d_icf_fb,
    uint32_t* __restrict__ d_icf_fb_cnt,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if (!(fj.func_flags & 512u)) return;
    uint32_t cid = d_icf_canon[jid];
    uint8_t ok = (cid < total_funcs) ? d_icf_ok[cid] : 0u;
    if (ok == 1u) {
        d_meta[jid] = d_meta[cid];
        return;
    }
    if (ok == 2u) {
        // Verify every post-PCH sym_id referenced by canonical IR resolves with matching linkage in dup TU!
        const TuEnv& dup_env = d_envs[fj.tu_id];
        const TuEnv& can_env = d_envs[d_jobs[cid].tu_id];
        int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
        uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
        bool is_kern = (dup_env.compile_flags & CF_KERNEL_MODEL) != 0;
        const IrFuncMeta fm = d_meta[cid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        bool all_ok = true;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp o = ops[k];
            if (ir_refs_sym(o.op, o.r2)) {
                uint32_t csid = (uint32_t)o.imm;
                if (csid >= pch_ns) {
                    int32_t dsid = icf_remap_sym(can_env, dup_env, d_src, csid);
                    if (dsid < 0) { all_ok = false; break; }
                    if (!is_kern && o.op != IR_CALL_SYM) {
                        const SymRec& csr = can_env.syms[csid];
                        const SymRec& dsr = dup_env.syms[dsid];
                        bool c_loc = (csr.linkage == LINK_STATIC || (csr.is_defined && csr.section != SEC_UNDEF));
                        bool d_loc = (dsr.linkage == LINK_STATIC || (dsr.is_defined && dsr.section != SEC_UNDEF));
                        if (c_loc != d_loc) { all_ok = false; break; }
                    }
                }
            }
        }
        if (all_ok) {
            d_meta[jid] = fm;
            return;
        }
    }
    fj.func_flags &= ~512u;
    uint32_t pos = atomicAdd(d_icf_fb_cnt, 1u);
    d_icf_fb[pos] = jid;
}

__global__ void k_icf_mark_keep(
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    uint32_t fl = d_jobs[jid].func_flags;
    if ((fl & 512u) && (fl & 4u)) {
        uint32_t cid = d_icf_canon[jid];
        if (cid < total_funcs) atomicOr(&d_jobs[cid].func_flags, 1024u); // FJ_ICF_KEEP_IR
    }
}

__global__ void k_icf_scatter_code(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if ((fj.func_flags & 512u) && !(fj.func_flags & 16u)) {
        uint32_t cid = d_icf_canon[jid];
        const FuncJob& cj = d_jobs[cid];
        fj.code_off    = cj.code_off;
        fj.code_len    = cj.code_len;
        fj.error_code  = cj.error_code;
        d_meta[jid].used_callee_mask = d_meta[cid].used_callee_mask;
        for (uint32_t r = 0; r < NUM_CALLEE_SAVED; r++) d_meta[jid].callee_slot[r] = d_meta[cid].callee_slot[r];
        if (d_icf_ok[cid] == 2u && cj.reloc_count > 0u) {
            uint32_t roff = atomicAdd(d_reloc_bump, cj.reloc_count);
            if (roff + cj.reloc_count <= reloc_arena_cap) {
                const TuEnv& dup_env = d_envs[fj.tu_id];
                const TuEnv& can_env = d_envs[cj.tu_id];
                int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
                uint32_t pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
                for (uint32_t r = 0; r < cj.reloc_count; r++) {
                    RelocRec rr = d_reloc_arena[cj.reloc_off + r];
                    if (rr.target_kind == REL_SYM && rr.target_id >= pch_ns) {
                        int32_t dsid = icf_remap_sym(can_env, dup_env, d_src, rr.target_id);
                        if (dsid >= 0) rr.target_id = (uint32_t)dsid;
                    }
                    d_reloc_arena[roff + r] = rr;
                }
                fj.reloc_off   = roff;
                fj.reloc_count = cj.reloc_count;
            } else {
                fj.reloc_off   = 0;
                fj.reloc_count = 0;
                fj.error_code  = -99;
            }
        } else {
            fj.reloc_off   = cj.reloc_off;
            fj.reloc_count = cj.reloc_count;
        }
    }
}

__global__ void k_icf_clear_dead_canons(
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t total_funcs)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if ((fj.func_flags & 16u) && (fj.func_flags & 1024u)) {
        fj.code_len = 0;
        fj.reloc_count = 0;
        d_meta[jid].ir_len = 0;
    }
}

// Kernel D1: Zero-Divergence 1-Warp-Per-Function Parser -> Compact Flat IR Arena!
// Launched as <<<min(total_funcs, 640), 1>>> (up to 640 independent warps across 40 SMs = 16 blocks/SM, ZERO divergence!).
// Warp-cooperative ballot-accelerated `(` <-> `)` and `[` <-> `]` matcher for all live functions!
// Populates `ts.d_match` & `pch_ts.d_match` in <0.4ms so O(1) paren peeling, const_memo, & paren fast-paths fire!
__global__ void k_match_func_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const uint32_t* __restrict__ d_job_par_id,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    uint32_t* __restrict__ d_wave_has_asm)
{
    __shared__ uint32_t s_pstack[4][128];
    __shared__ uint32_t s_bstack[4][64];
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t* pstk = s_pstack[wid];
    uint32_t* bstk = s_bstack[wid];

    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        const FuncJob fj = d_jobs[jid];
        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
        if (in_pch && (fj.func_flags & 512u)) continue; // Canonical PCH job already matches pch_ts.d_match!
        const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
        uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
        uint32_t bs = fj.body_start;
        uint32_t be = fj.body_end;
        if (!match || bs >= be) continue;

        int psp = 0, bsp = 0;
        for (uint32_t base = bs; base <= be; base += 32u) {
            uint32_t p = base + lane;
            uint8_t k = (p <= be) ? __ldg(kinds + p) : 0u;
            uint32_t lp_mask = __ballot_sync(0xFFFFFFFFu, k == TK_LPAREN);
            uint32_t rp_mask = __ballot_sync(0xFFFFFFFFu, k == TK_RPAREN);
            uint32_t p_mask  = lp_mask | rp_mask;
            uint32_t lb_mask = __ballot_sync(0xFFFFFFFFu, k == TK_LBRACK);
            uint32_t rb_mask = __ballot_sync(0xFFFFFFFFu, k == TK_RBRACK);
            uint32_t b_mask  = lb_mask | rb_mask;
            if (d_wave_has_asm && __any_sync(0xFFFFFFFFu, k == TK_ASM)) {
                if (lane == 0u) atomicOr(d_wave_has_asm, 1u);
            }
            if (lane == 0u) {
                while (p_mask) {
                    int bit = __ffs(p_mask) - 1;
                    p_mask &= (p_mask - 1u);
                    uint32_t idx = base + (uint32_t)bit;
                    if (lp_mask & (1u << bit)) {
                        if (psp < 128) pstk[psp] = idx;
                        psp++;
                    } else if (psp > 0) {
                        psp--;
                        if (psp < 128) {
                            uint32_t lp = pstk[psp];
                            match[lp]  = idx;
                            match[idx] = lp;
                        }
                    }
                }
                while (b_mask) {
                    int bit = __ffs(b_mask) - 1;
                    b_mask &= (b_mask - 1u);
                    uint32_t idx = base + (uint32_t)bit;
                    if (lb_mask & (1u << bit)) {
                        if (bsp < 64) bstk[bsp] = idx;
                        bsp++;
                    } else if (bsp > 0) {
                        bsp--;
                        if (bsp < 64) {
                            uint32_t lb = bstk[bsp];
                            match[lb]  = idx;
                            match[idx] = lb;
                        }
                    }
                }
            }
        }
    }
}

// Match `(` <-> `)` & `[` <-> `]` for pruned inline-only helpers (`is_inline_asm == 1`) that get inlined into callers!
// Runs ONLY on `bfs_alive` functions (~55K instead of 3.04M)!
__global__ void k_match_inline_helper_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    uint32_t bfs_alive,
    uint32_t* __restrict__ d_wave_has_asm)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    const FuncJob fj = d_flat_raw[jid];
    if (!(fj.func_flags & 2u)) return; // only pruned inline-only helpers (standalone live funcs matched above!)
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
    uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start, be = fj.body_end;
    if (!match || bs >= be) return;
    uint32_t pstk[64], bstk[32];
    int psp = 0, bsp = 0;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ASM && d_wave_has_asm) atomicOr(d_wave_has_asm, 1u);
        if (k == TK_LPAREN) { if (psp < 64) pstk[psp] = p; psp++; }
        else if (k == TK_RPAREN && psp > 0) { psp--; if (psp < 64) { uint32_t lp = pstk[psp]; match[lp] = p; match[p] = lp; } }
        else if (k == TK_LBRACK) { if (bsp < 32) bstk[bsp] = p; bsp++; }
        else if (k == TK_RBRACK && bsp > 0) { bsp--; if (bsp < 32) { uint32_t lb = bstk[bsp]; match[lb] = p; match[p] = lb; } }
    }
}

// ============================================================
// Intra-Function Parallel ParseIR Planner (PAR_SWITCH / PAR_IFCHAIN / PAR_SEQ)
// Scans top <= PAR_MAX_FUNCS heavy functions (>= 2000 toks) in < 0.1ms using O(1) d_match jumps!
// ============================================================
__device__ __forceinline__ bool par_is_possible_decl_start(
    const uint8_t* __restrict__ kinds, uint32_t p, uint32_t be)
{
    uint8_t k = __ldg(kinds + p);
    switch (k) {
        case TK_AUTO: case TK_BOOL: case TK_CHAR_KW: case TK_COMPLEX:
        case TK_CONST: case TK_DOUBLE: case TK_ENUM: case TK_EXTERN:
        case TK_FLOAT_KW: case TK_INLINE: case TK_INT_KW: case TK_LONG:
        case TK_REGISTER: case TK_RESTRICT: case TK_SHORT: case TK_SIGNED:
        case TK_STATIC: case TK_STRUCT: case TK_TYPEDEF: case TK_UNION:
        case TK_UNSIGNED: case TK_VOID: case TK_VOLATILE:
        case TK_ATTRIBUTE: case TK_EXTENSION: case TK_TYPEOF:
        case TK_ALIGNAS: case TK_NORETURN: case TK_THREAD:
        case TK_BUILTIN_VA_LIST: case TK_AUTO_TYPE:
            return true;
        case TK_IDENT:
            if (p + 1u < be) {
                uint8_t k1 = __ldg(kinds + p + 1u);
                if (k1 == TK_IDENT || k1 == TK_STAR || k1 == TK_CONST ||
                    k1 == TK_VOLATILE || k1 == TK_RESTRICT || k1 == TK_ATTRIBUTE) {
                    return true;
                }
            }
            return false;
        default:
            return false;
    }
}

__device__ bool par_advance_stmt(
    const uint8_t* __restrict__ kinds,
    const uint32_t* __restrict__ match,
    uint32_t& p, uint32_t be, int depth)
{
    if (depth > 32 || p >= be) return false;
    // Consume leading `ident:` labels
    while (p + 1u < be && __ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_COLON) {
        p += 2u;
    }
    if (p >= be) return true;
    uint8_t k = __ldg(kinds + p);
    if (k == TK_SEMI) { p++; return true; }
    if (k == TK_LBRACE) {
        uint32_t rb = __ldg(match + p);
        if (rb == UINT32_MAX || rb >= be) return false;
        p = rb + 1u;
        return true;
    }
    if (k == TK_IF) {
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
        while (p < be && __ldg(kinds + p) == TK_ELSE) {
            p++;
            if (p < be && __ldg(kinds + p) == TK_IF) {
                p++;
                if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
                uint32_t rp2 = __ldg(match + p);
                if (rp2 == UINT32_MAX || rp2 >= be) return false;
                p = rp2 + 1u;
                if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
            } else {
                if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
                break;
            }
        }
        return true;
    }
    if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        return par_advance_stmt(kinds, match, p, be, depth + 1);
    }
    if (k == TK_DO) {
        p++;
        if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
        if (p >= be || __ldg(kinds + p) != TK_WHILE) return false;
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        if (p < be && __ldg(kinds + p) == TK_SEMI) p++;
        return true;
    }
    // Expression statement / declaration / return / goto / asm -> scan to `;` using O(1) match jumps!
    while (p < be) {
        uint8_t tk = __ldg(kinds + p);
        if (tk == TK_SEMI) { p++; return true; }
        if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
            uint32_t m = __ldg(match + p);
            if (m == UINT32_MAX || m >= be) return false;
            p = m + 1u;
            continue;
        }
        if (tk == TK_RBRACE) return false;
        p++;
    }
    return false;
}

static constexpr uint32_t SOLO_MAX_ITEMS = PAR_MAX_FUNCS;

__global__ void k_par_plan_splits(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t cand_n,
    uint32_t par_min_toks,
    uint32_t par_min_region,
    ParFuncDesc* __restrict__ d_par_funcs,
    ParChunkResult* __restrict__ d_par_chunks,
    uint32_t max_par_chunks,
    uint32_t* __restrict__ d_job_par_id,
    uint32_t* __restrict__ d_solo_ids,
    uint32_t* __restrict__ d_solo_toks,
    uint32_t* __restrict__ d_par_toks,
    uint32_t* __restrict__ d_par_ctrl) // [0]=n_par_funcs, [1]=n_par_chunks, [2]=sw_cnt, [3]=if_cnt, [4]=seq_cnt, [5]=has_asm, [6]=n_fb, [7]=n_solo
{
    __shared__ uint32_t s_cs[1024];
    __shared__ uint32_t s_ce[1024];
    __shared__ uint32_t s_if_cs[1024];
    __shared__ uint32_t s_if_ce[1024];
    __shared__ uint8_t  s_fl[1024]; // bit0=maybe_decl, bit1=has_term, bit2=starts_with_label

    uint32_t slot = blockIdx.x;
    if (slot >= cand_n || threadIdx.x != 0) return;

    uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
    const FuncJob fj = d_jobs[jid];
    if ((fj.func_flags & 512u) || (d_job_par_id && d_job_par_id[jid] != UINT32_MAX)) return; // a duplicate of another function
    if (fj.tok_len < par_min_toks) {
        if (fj.tok_len >= 1800u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t*  kinds = in_pch ? pch_ts.d_kind  : ts.d_kind;
    const uint32_t* match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;
    if (!match || bs + 2u >= be || __ldg(kinds + bs) != TK_LBRACE || __ldg(kinds + be) != TK_RBRACE) {
        if (fj.tok_len >= 1800u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }

    uint8_t  mode = PAR_NONE;
    uint32_t split_lb = bs, split_rb = be;
    uint32_t seq_s = 0, seq_e = 0;
    uint32_t num_chunks = 0;
    uint32_t c_starts[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t c_ends[PAR_MAX_CHUNKS_PER_FUNC];

    auto partition_items = [&](const uint32_t* cs, const uint32_t* ce, uint32_t n_items, uint32_t total_span) -> uint32_t {
        if (n_items < 2u || total_span < par_min_region) return 0u;
        uint32_t k_tgt = total_span / PAR_TARGET_CHUNK_TOKS;
        if (k_tgt < 2u) k_tgt = 2u;
        if (k_tgt > PAR_MAX_CHUNKS_PER_FUNC) k_tgt = PAR_MAX_CHUNKS_PER_FUNC;
        if (k_tgt > n_items) k_tgt = n_items;
        uint32_t tgt_sz = (total_span + k_tgt - 1u) / k_tgt;
        uint32_t nc = 0;
        uint32_t i = 0;
        while (i < n_items && nc < PAR_MAX_CHUNKS_PER_FUNC) {
            uint32_t st = cs[i];
            uint32_t en = ce[i];
            if (nc + 1u == PAR_MAX_CHUNKS_PER_FUNC) {
                en = ce[n_items - 1u];
                c_starts[nc] = st;
                c_ends[nc]   = en;
                nc++;
                break;
            }
            i++;
            while (i < n_items && (en - st) < tgt_sz) {
                if (nc == 0u && i + 1u == n_items && (en - st) >= 256u) break;
                en = ce[i];
                i++;
            }
            c_starts[nc] = st;
            c_ends[nc]   = en;
            nc++;
        }
        return nc;
    };

    auto try_seq_block = [&](uint32_t blk_lb, uint32_t blk_rb, bool allow_ifchain) -> bool {
        uint32_t n_stmts = 0;
        uint32_t p = blk_lb + 1u;
        bool ok_walk = true;
        uint32_t big_if_s = 0, big_if_e = 0, big_if_len = 0;
        while (p < blk_rb && n_stmts < 1024u) {
            uint32_t st = p;
            uint8_t k0 = __ldg(kinds + st);
            bool starts_lbl = (st + 1u < blk_rb && k0 == TK_IDENT && __ldg(kinds + st + 1u) == TK_COLON);
            uint32_t q = st;
            while (q + 1u < blk_rb && __ldg(kinds + q) == TK_IDENT && __ldg(kinds + q + 1u) == TK_COLON) q += 2u;
            uint8_t k_after_lbl = (q < blk_rb) ? __ldg(kinds + q) : TK_EOF;
            bool mdecl = (q < blk_rb) && par_is_possible_decl_start(kinds, q, blk_rb);
            bool is_term = (k_after_lbl == TK_RETURN || k_after_lbl == TK_GOTO || k_after_lbl == TK_BREAK || k_after_lbl == TK_CONTINUE);
            if (!par_advance_stmt(kinds, match, p, blk_rb, 0) || p <= st) { ok_walk = false; break; }
            // Treat `x &= const_zero;` (Linux `ia32_frame &= ...` / `ia32_fxstate &= ...`) as a PAR_SEQ barrier
            // so it executes in the skeleton before snapshot_par_state!
            if (!mdecl && q + 1u < p && __ldg(kinds + q) == TK_IDENT && __ldg(kinds + q + 1u) == TK_AND_ASSIGN) {
                mdecl = true;
            }
            s_cs[n_stmts] = st;
            s_ce[n_stmts] = p;
            s_fl[n_stmts] = (mdecl ? 1u : 0u) | (is_term ? 2u : 0u) | (starts_lbl ? 4u : 0u);
            n_stmts++;
            if (allow_ifchain && !starts_lbl && k_after_lbl == TK_IF && (p - st) > big_if_len) {
                big_if_len = p - st;
                big_if_s   = st;
                big_if_e   = p;
            }
        }
        if (!ok_walk) return false;

        // Giant top-level `if (...) ... else if (...) ...` chain!
        if (allow_ifchain && big_if_len >= par_min_region && big_if_len * 2u >= fj.tok_len) {
            uint32_t n_arms = 0;
            uint32_t ip = big_if_s;
            bool ok_if = true;
            while (ip < big_if_e && __ldg(kinds + ip) == TK_IF && n_arms < 1024u) {
                uint32_t a_if = ip;
                ip++;
                if (ip >= big_if_e || __ldg(kinds + ip) != TK_LPAREN) { ok_if = false; break; }
                uint32_t rp = __ldg(match + ip);
                if (rp == UINT32_MAX || rp >= big_if_e) { ok_if = false; break; }
                ip = rp + 1u;
                if (!par_advance_stmt(kinds, match, ip, big_if_e, 0)) { ok_if = false; break; }
                uint32_t a_end = ip;
                s_if_cs[n_arms] = a_if;
                s_if_ce[n_arms] = a_end;
                n_arms++;
                if (ip < big_if_e && __ldg(kinds + ip) == TK_ELSE) {
                    if (ip + 1u < big_if_e && __ldg(kinds + ip + 1u) == TK_IF) {
                        ip++;
                        continue;
                    } else {
                        s_if_ce[n_arms - 1u] = big_if_e;
                        ip = big_if_e;
                        break;
                    }
                } else {
                    break;
                }
            }
            if (n_arms == 1024u) s_if_ce[n_arms - 1u] = big_if_e; // the last chunk takes the rest of the chain
            if (ok_if && n_arms >= 3u) {
                uint32_t nc = partition_items(s_if_cs, s_if_ce, n_arms, big_if_len);
                if (nc >= 2u) {
                    mode       = PAR_IFCHAIN;
                    split_lb   = blk_lb;
                    split_rb   = blk_rb;
                    seq_s      = big_if_s;
                    seq_e      = big_if_e;
                    num_chunks = nc;
                    return true;
                }
            }
        }

        // Giant contiguous non-declaration statement run (`PAR_SEQ`)!
        if (n_stmts >= 2u) {
            uint32_t best_r0 = 0, best_r1 = 0, best_rlen = 0;
            uint32_t cur_r0 = 0;
            for (uint32_t i = 0; i <= n_stmts; i++) {
                bool split_here = (i == n_stmts) || ((s_fl[i] & 1u) != 0);
                if (!split_here && i > cur_r0 && (s_fl[i - 1u] & 2u) && !(s_fl[i] & 4u)) {
                    split_here = true;
                }
                if (split_here) {
                    if (i > cur_r0 + 1u) {
                        uint32_t rlen = s_ce[i - 1u] - s_cs[cur_r0];
                        if (rlen > best_rlen) {
                            best_rlen = rlen;
                            best_r0   = cur_r0;
                            best_r1   = i;
                        }
                    }
                    cur_r0 = (i < n_stmts && (s_fl[i] & 1u)) ? (i + 1u) : i;
                }
            }
            if (best_rlen >= par_min_region && best_rlen * 3u >= fj.tok_len && (best_r1 - best_r0) >= 2u) {
                uint32_t m = best_r1 - best_r0;
                for (uint32_t i = 0; i < m; i++) {
                    s_cs[i] = s_cs[best_r0 + i];
                    s_ce[i] = s_ce[best_r0 + i];
                }
                uint32_t nc = partition_items(s_cs, s_ce, m, best_rlen);
                if (nc >= 2u) {
                    mode       = PAR_SEQ;
                    split_lb   = blk_lb;
                    split_rb   = blk_rb;
                    seq_s      = s_cs[0];
                    seq_e      = s_ce[m - 1u];
                    num_chunks = nc;
                    return true;
                }
            }
        }
        return false;
    };

    // Priority 1: Search for largest giant `switch (expr) { ... }` AND largest giant loop `{ ... }` body in ONE fast O(1)-jump scan!
    uint32_t best_sw_lb = 0, best_sw_rb = 0, best_sw_len = 0;
    uint32_t best_lp_lb = 0, best_lp_rb = 0, best_lp_len = 0;
    for (uint32_t p = bs + 1u; p < be; ) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ASSIGN && p + 1u < be && __ldg(kinds + p + 1u) == TK_LBRACE) {
            uint32_t rb = __ldg(match + p + 1u);
            if (rb != UINT32_MAX && rb < be) { p = rb + 1u; continue; }
        }
        if (k == TK_SWITCH && p + 2u < be && __ldg(kinds + p + 1u) == TK_LPAREN) {
            uint32_t rp = __ldg(match + p + 1u);
            if (rp != UINT32_MAX && rp + 1u < be && __ldg(kinds + rp + 1u) == TK_LBRACE) {
                uint32_t lb = rp + 1u;
                uint32_t rb = __ldg(match + lb);
                if (rb != UINT32_MAX && rb < be) {
                    uint32_t sl = rb - lb;
                    if (sl > best_sw_len) {
                        best_sw_len = sl;
                        best_sw_lb  = lb;
                        best_sw_rb  = rb;
                        if (sl * 2u >= fj.tok_len) break;
                    }
                }
            }
            if (rp != UINT32_MAX && rp < be) { p = rp + 1u; continue; }
        }
        if ((k == TK_FOR || k == TK_WHILE) && p + 2u < be && __ldg(kinds + p + 1u) == TK_LPAREN) {
            uint32_t rp = __ldg(match + p + 1u);
            if (rp != UINT32_MAX && rp + 1u < be && __ldg(kinds + rp + 1u) == TK_LBRACE) {
                uint32_t lb = rp + 1u;
                uint32_t rb = __ldg(match + lb);
                if (rb != UINT32_MAX && rb < be) {
                    uint32_t ll = rb - lb;
                    if (ll > best_lp_len) {
                        best_lp_len = ll;
                        best_lp_lb  = lb;
                        best_lp_rb  = rb;
                    }
                }
            }
            if (rp != UINT32_MAX && rp < be) { p = rp + 1u; continue; }
        }
        if (k == TK_DO && p + 1u < be && __ldg(kinds + p + 1u) == TK_LBRACE) {
            uint32_t lb = p + 1u;
            uint32_t rb = __ldg(match + lb);
            if (rb != UINT32_MAX && rb < be) {
                uint32_t ll = rb - lb;
                if (ll > best_lp_len) {
                    best_lp_len = ll;
                    best_lp_lb  = lb;
                    best_lp_rb  = rb;
                }
            }
        }
        if (k == TK_LPAREN || k == TK_LBRACK) {
            uint32_t m = __ldg(match + p);
            if (m != UINT32_MAX && m < be) { p = m + 1u; continue; }
        }
        p++;
    }

    if (best_sw_len >= par_min_region && best_sw_len * 2u >= fj.tok_len) {
        uint32_t n_arms = 0;
        uint32_t p = best_sw_lb + 1u;
        bool prev_was_case_colon = false;
        while (p < best_sw_rb) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_LBRACE || k == TK_LPAREN || k == TK_LBRACK) {
                uint32_t m = __ldg(match + p);
                if (m == UINT32_MAX || m >= best_sw_rb) { n_arms = 0; break; }
                p = m + 1u;
                prev_was_case_colon = false;
                continue;
            }
            if (k == TK_CASE || k == TK_DEFAULT) {
                if (!prev_was_case_colon && n_arms < 1024u) {
                    s_cs[n_arms++] = p;
                }
                p++;
                while (p < best_sw_rb) {
                    uint8_t ck = __ldg(kinds + p);
                    if (ck == TK_LPAREN || ck == TK_LBRACK) {
                        uint32_t m = __ldg(match + p);
                        if (m == UINT32_MAX || m >= best_sw_rb) { p = best_sw_rb; break; }
                        p = m + 1u; continue;
                    }
                    if (ck == TK_COLON) { p++; break; }
                    p++;
                }
                prev_was_case_colon = true;
                continue;
            }
            prev_was_case_colon = false;
            p++;
        }
        if (n_arms >= 2u) {
            for (uint32_t i = 0; i < n_arms; i++) {
                s_ce[i] = (i + 1u < n_arms) ? s_cs[i + 1u] : best_sw_rb;
            }
            uint32_t span = best_sw_rb - s_cs[0];
            uint32_t nc = partition_items(s_cs, s_ce, n_arms, span);
            if (nc >= 2u) {
                mode       = PAR_SWITCH;
                split_lb   = best_sw_lb;
                split_rb   = best_sw_rb;
                seq_s      = s_cs[0];
                seq_e      = best_sw_rb;
                num_chunks = nc;
            }
        }
    }

    // Priority 2 (PAR_IFCHAIN) & Priority 3 (top-level PAR_SEQ)
    if (mode == PAR_NONE) {
        try_seq_block(bs, be, true);
    }
    // Priority 4 (giant loop `{ ... }` body PAR_SEQ or PAR_IFCHAIN, e.g. blake2s_compress_generic, KeccakF1600Step!)
    if (mode == PAR_NONE && best_lp_len >= par_min_region && best_lp_len * 2u >= fj.tok_len) {
        try_seq_block(best_lp_lb, best_lp_rb, true);
    }

    // Priority 5: Iteratively peel single dominant inner `{ ... }` block (up to 4 levels deep!)
    // Splits `xbr_filter` (for -> for -> if/else if) and `planarCopyWrapper` (for -> else -> if -> if/else if)!
    if (mode == PAR_NONE) {
        uint32_t cur_lb = bs, cur_rb = be;
        for (int peel = 0; peel < 4 && mode == PAR_NONE; peel++) {
            uint32_t sub_lb = 0, sub_rb = 0, sub_len = 0;
            uint32_t p = cur_lb + 1u;
            while (p < cur_rb) {
                uint8_t k = __ldg(kinds + p);
                if (k == TK_ASSIGN && p + 1u < cur_rb && __ldg(kinds + p + 1u) == TK_LBRACE) {
                    uint32_t m = __ldg(match + p + 1u);
                    if (m != UINT32_MAX && m < cur_rb) { p = m + 1u; continue; }
                }
                if (k == TK_LPAREN || k == TK_LBRACK) {
                    uint32_t m = __ldg(match + p);
                    if (m != UINT32_MAX && m < cur_rb) { p = m + 1u; continue; }
                }
                if (k == TK_LBRACE) {
                    uint32_t m = __ldg(match + p);
                    if (m != UINT32_MAX && m < cur_rb) {
                        uint32_t sl = m - p;
                        if (sl > sub_len) { sub_len = sl; sub_lb = p; sub_rb = m; }
                        p = m + 1u;
                        continue;
                    }
                }
                p++;
            }
            if (sub_len < par_min_region || sub_len * 2u < fj.tok_len) break;
            if (try_seq_block(sub_lb, sub_rb, true)) break;
            cur_lb = sub_lb; cur_rb = sub_rb;
        }
    }

    if (mode == PAR_NONE || num_chunks < 2u) {
        if (fj.tok_len >= 1200u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }

    uint32_t pfid = atomicAdd(&d_par_ctrl[0], 1u);
    if (pfid >= PAR_MAX_FUNCS) return;
    if (d_par_toks) d_par_toks[pfid] = fj.tok_len;
    uint32_t cbase = atomicAdd(&d_par_ctrl[1], num_chunks);
    if (cbase + num_chunks > max_par_chunks) {
        ParFuncDesc& pd = d_par_funcs[pfid];
        pd.jid = jid; pd.mode = PAR_NONE; pd.num_chunks = 0; pd.chunk_base = 0; pd.skel_ok = 0;
        d_job_par_id[jid] = pfid;
        return;
    }

    if (mode == PAR_SWITCH) atomicAdd(&d_par_ctrl[2], 1u);
    else if (mode == PAR_IFCHAIN) atomicAdd(&d_par_ctrl[3], 1u);
    else atomicAdd(&d_par_ctrl[4], 1u);

    ParFuncDesc& pd = d_par_funcs[pfid];
    pd.jid          = jid;
    pd.mode         = mode;
    pd.has_outer_loop = 0;
    pd.has_const_local = 0;
    pd.split_lbrace = split_lb;
    pd.split_rbrace = split_rb;
    pd.seq_start_tok = seq_s;
    pd.seq_end_tok   = seq_e;
    pd.num_chunks   = num_chunks;
    pd.chunk_base   = cbase;
    pd.skel_ok      = 0;
    for (uint32_t c = 0; c < num_chunks; c++) {
        pd.chunk_start[c] = c_starts[c];
        pd.chunk_end[c]   = c_ends[c];
        uint32_t cid = cbase + c;
        ParChunkResult& cr = d_par_chunks[cid];
        cr.par_fid    = pfid;
        cr.chunk_idx  = c;
        cr.tok_start  = c_starts[c];
        cr.tok_end    = c_ends[c];
        cr.ir_off     = 0;
        cr.ir_len     = 0;
        cr.abort_flag = 0;
        cr.err_code   = 0;
    }
    d_job_par_id[jid] = pfid;
}

// ============================================================
// 128-Thread-Per-Function Parallel IR Stitcher for Split Functions (< 0.15ms!)
// ============================================================
__global__ void k_par_stitch(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    const ParFuncDesc* __restrict__ d_par_funcs,
    uint32_t n_par_funcs,
    const ParChunkResult* __restrict__ d_par_chunks,
    uint32_t* __restrict__ d_fallback_jids,
    uint32_t* __restrict__ d_fallback_cnt)
{
    uint32_t pfid = blockIdx.x;
    if (pfid >= n_par_funcs) return;
    uint32_t tid = threadIdx.x;
    const ParFuncDesc& pd = d_par_funcs[pfid];
    uint32_t jid = pd.jid;

    __shared__ uint32_t s_ok;
    __shared__ uint32_t s_chunk_base[PAR_MAX_CHUNKS_PER_FUNC];
    __shared__ uint8_t  s_chunk_drop[PAR_MAX_CHUNKS_PER_FUNC];
    __shared__ uint32_t s_j_after_body;
    __shared__ uint32_t s_disp_pos;
    __shared__ uint32_t s_suffix_base;
    __shared__ uint32_t s_suffix_len;
    __shared__ uint32_t s_final_len;
    __shared__ int32_t  s_suffix_delta;
    __shared__ int32_t  s_max_frame;
    __shared__ uint32_t s_final_ir_off;
    __shared__ int32_t  s_final_default_pos;

    if (tid == 0) {
        s_ok = 0u;
        if (pd.skel_ok != SKEL_SPLIT) {
            // Skeleton never hit split point (e.g. constant switch or dead branch):
            // If skeleton compiled cleanly, d_meta[jid] already holds the complete valid IR!
            if (pd.skel_ok == SKEL_BAD || d_jobs[jid].error_code != 0) {
                uint32_t fi = atomicAdd(d_fallback_cnt, 1u);
                if (fi < PAR_MAX_FUNCS) d_fallback_jids[fi] = jid;
            }
        } else {
            bool all_ok = true;
            uint32_t cur_pos = pd.hole_ir_pos;
            int32_t max_fr = pd.skel_frame_used;
            int32_t def_pos = -1;
            uint32_t disp_ops = 0;

            bool prev_dead = false;
            for (uint32_t c = 0; c < pd.num_chunks; c++) {
                const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                if (cr.abort_flag != 0u || cr.err_code != 0) { all_ok = false; break; }
                bool has_top_lbl = false;
                for (uint32_t li = 0; li < cr.num_labels; li++) {
                    if (cr.labels[li].inline_id == 0u) { has_top_lbl = true; break; }
                }
                bool drop = (pd.mode == PAR_SEQ && prev_dead && !has_top_lbl);
                s_chunk_drop[c] = drop ? 1u : 0u;
                s_chunk_base[c] = cur_pos;
                if (drop) continue;
                if (pd.mode == PAR_SWITCH) {
                    if (cr.default_pos >= 0) def_pos = (int32_t)(cur_pos + (uint32_t)cr.default_pos);
                    for (uint32_t i = 0; i < cr.num_cases; i++) {
                        int64_t v = cr.cases[i].val;
                        disp_ops += (v >= -2147483648LL && v <= 2147483647LL) ? 2u : 3u;
                    }
                }
                cur_pos += cr.ir_len;
                if (cr.frame_used > max_fr) max_fr = cr.frame_used;
                if (pd.mode == PAR_SEQ) prev_dead = (cr.ended_dead != 0u);
            }

            if (all_ok) {
                uint32_t after_chunks = cur_pos;
                if (pd.mode == PAR_SWITCH) {
                    s_j_after_body = after_chunks;
                    s_disp_pos     = after_chunks + 1u;
                    uint32_t total_disp = 1u + disp_ops + (def_pos >= 0 ? 1u : 0u);
                    s_suffix_base  = s_disp_pos + total_disp;
                } else {
                    s_j_after_body = UINT32_MAX;
                    s_disp_pos     = UINT32_MAX;
                    s_suffix_base  = after_chunks;
                }
                s_suffix_len        = (pd.skel_ir_len >= pd.suffix_skel_pos) ? (pd.skel_ir_len - pd.suffix_skel_pos) : 0u;
                s_final_len         = s_suffix_base + s_suffix_len;
                s_suffix_delta      = (int32_t)s_suffix_base - (int32_t)pd.suffix_skel_pos;
                s_max_frame         = max_fr;
                s_final_default_pos = def_pos;

                uint32_t foff = atomicAdd(d_ir_bump, s_final_len);
                if (foff + s_final_len <= ir_arena_cap) {
                    s_final_ir_off = foff;
                    s_ok = 1u;
                } else {
                    all_ok = false;
                }
            }

            if (!all_ok) {
                uint32_t fi = atomicAdd(d_fallback_cnt, 1u);
                if (fi < PAR_MAX_FUNCS) d_fallback_jids[fi] = jid;
            }
        }
    }
    __syncthreads();
    if (!s_ok) return;

    const IrOp* skel_ops = d_ir_arena + pd.skel_ir_off;
    IrOp* dst = d_ir_arena + s_final_ir_off;

    // 1. Copy PREFIX [0 .. hole_ir_pos) with suffix branch shifting
    for (uint32_t i = tid; i < pd.hole_ir_pos; i += blockDim.x) {
        IrOp o = skel_ops[i];
        if (ir_is_branch(o.op) && o.imm != UINT32_MAX && o.imm >= pd.suffix_skel_pos) {
            o.imm = (uint64_t)((int64_t)o.imm + (int64_t)s_suffix_delta);
        }
        dst[i] = o;
    }

    // 2. Copy SUFFIX [suffix_skel_pos .. skel_ir_len) with suffix branch shifting
    for (uint32_t i = tid; i < s_suffix_len; i += blockDim.x) {
        IrOp o = skel_ops[pd.suffix_skel_pos + i];
        if (ir_is_branch(o.op) && o.imm != UINT32_MAX && o.imm >= pd.suffix_skel_pos) {
            o.imm = (uint64_t)((int64_t)o.imm + (int64_t)s_suffix_delta);
        }
        dst[s_suffix_base + i] = o;
    }

    // 3. Copy all K chunk IR arrays with chunk-base branch shifting
    for (uint32_t c = 0; c < pd.num_chunks; c++) {
        if (s_chunk_drop[c]) continue;
        const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
        const IrOp* c_ops = d_ir_arena + cr.ir_off;
        uint32_t cbase = s_chunk_base[c];
        for (uint32_t i = tid; i < cr.ir_len; i += blockDim.x) {
            IrOp o = c_ops[i];
            if (ir_is_branch(o.op) && o.imm != UINT32_MAX) {
                o.imm += (uint64_t)cbase;
            }
            dst[cbase + i] = o;
        }
    }
    __syncthreads();

    // 4. Thread 0 emits switch dispatch, patches frame / break / exit / cont / ret / unified gotos!
    if (tid == 0) {
        auto shift_skel = [&](uint32_t pos) -> uint32_t {
            if (pos == UINT32_MAX) return UINT32_MAX;
            return (pos >= pd.suffix_skel_pos) ? (uint32_t)((int32_t)pos + s_suffix_delta) : pos;
        };

        // Patch prologue stack frame size (16-byte aligned!)
        uint32_t aligned_fr = ((uint32_t)s_max_frame + 15u) & ~15u;
        dst[pd.frame_imm_at].imm = aligned_fr;

        // Emit switch dispatch chain (if PAR_SWITCH)
        if (pd.mode == PAR_SWITCH) {
            dst[s_j_after_body] = {IR_JMP, 0, 0, 0, 0, s_suffix_base};
            dst[pd.sw_j_disp].imm = s_disp_pos;
            uint32_t wp = s_disp_pos;
            dst[wp++] = {IR_MOV_RM64, RAX, RBP, 0, 0, (uint64_t)(int64_t)pd.sw_expr_slot};
            for (uint32_t c = 0; c < pd.num_chunks; c++) {
                const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                uint32_t cbase = s_chunk_base[c];
                for (uint32_t i = 0; i < cr.num_cases; i++) {
                    int64_t val = cr.cases[i].val;
                    uint32_t tgt = cbase + cr.cases[i].target_pos;
                    if (val >= -2147483648LL && val <= 2147483647LL) {
                        dst[wp++] = {IR_CMP_RI64, RAX, 0, 0, 0, (uint64_t)val};
                    } else {
                        dst[wp++] = {IR_MOV_RI64, RCX, 0, 0, 0, (uint64_t)val};
                        dst[wp++] = {IR_CMP_RR64, RAX, RCX, 0, 0, 0};
                    }
                    dst[wp++] = {IR_JCC, CC_E, 0, 0, 0, tgt};
                }
            }
            if (s_final_default_pos >= 0) {
                dst[wp++] = {IR_JMP, 0, 0, 0, 0, (uint64_t)(uint32_t)s_final_default_pos};
            }
        }

        uint32_t final_epi_pos  = shift_skel(pd.skel_epi_pos);
        uint32_t final_cont_pos = shift_skel(pd.skel_cont_pos);
        uint32_t final_brk_pos  = (pd.mode != PAR_SWITCH && pd.has_outer_loop)
                                  ? shift_skel(pd.skel_brk_pos) : s_suffix_base;

        for (uint32_t c = 0; c < pd.num_chunks; c++) {
            if (s_chunk_drop[c]) continue;
            const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
            uint32_t cbase = s_chunk_base[c];
            if (final_brk_pos != UINT32_MAX) {
                for (uint32_t i = 0; i < cr.num_breaks; i++) dst[cbase + cr.break_patches[i]].imm = final_brk_pos;
            }
            for (uint32_t i = 0; i < cr.num_exits; i++)  dst[cbase + cr.exit_patches[i]].imm  = s_suffix_base;
            if (final_cont_pos != UINT32_MAX) {
                for (uint32_t i = 0; i < cr.num_conts; i++) dst[cbase + cr.cont_patches[i]].imm = final_cont_pos;
            }
            for (uint32_t i = 0; i < cr.num_rets; i++) dst[cbase + cr.ret_patches[i]].imm = final_epi_pos;
        }

        // Unified Goto Resolution (skeleton unresolved gotos + all chunk unresolved gotos!)
        const TuEnv& env = d_envs[d_jobs[jid].tu_id];
        auto find_lbl = [&](const GotoPatch& gp) -> uint32_t {
            const char* gstr = tu_str_ptr(env, d_src, gp.off);
            for (uint32_t l = 0; l < pd.skel_num_labels; l++) {
                const LabelRec& lr = pd.skel_labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(env, d_src, lr.off), lr.len, gstr, gp.len)) {
                    return shift_skel(lr.code_pos);
                }
            }
            for (uint32_t c = 0; c < pd.num_chunks; c++) {
                if (s_chunk_drop[c]) continue;
                const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                uint32_t cbase = s_chunk_base[c];
                for (uint32_t l = 0; l < cr.num_labels; l++) {
                    const LabelRec& lr = cr.labels[l];
                    if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                        dev_streq(tu_str_ptr(env, d_src, lr.off), lr.len, gstr, gp.len)) {
                        return cbase + lr.code_pos;
                    }
                }
            }
            return UINT32_MAX;
        };

        bool no_label = false;
        for (uint32_t g = 0; g < pd.skel_num_gotos; g++) {
            uint32_t tgt = find_lbl(pd.skel_gotos[g]);
            if (tgt != UINT32_MAX) dst[shift_skel(pd.skel_gotos[g].jmp_disp_at)].imm = tgt;
            else no_label = true;
        }
        for (uint32_t c = 0; c < pd.num_chunks; c++) {
            if (s_chunk_drop[c]) continue;
            const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
            uint32_t cbase = s_chunk_base[c];
            for (uint32_t g = 0; g < cr.num_gotos; g++) {
                uint32_t tgt = find_lbl(cr.gotos[g]);
                if (tgt != UINT32_MAX) dst[cbase + cr.gotos[g].jmp_disp_at].imm = tgt;
                else no_label = true;
            }
        }

        d_meta[jid] = {s_final_ir_off, s_final_len, 0, 0};
        d_jobs[jid].error_code = no_label ? ERR_NO_LABEL : 0;
    }
}

// ============================================================
// 256-Thread-Per-Array GPU-Parallel Deferred Local Static Array Initializer!
// Crushes FFmpeg xbmdec.c:get_nibble & xpmdec.c:hex_char_to_number (75K toks: 98ms -> <0.3ms!)
// ============================================================
__device__ __noinline__ bool par_static_eval_int(
    const TokenStreamSoA& cts, const TuEnv& env, const char* wave_src,
    uint32_t s, uint32_t e, int64_t& out_val)
{
    int64_t vst[24];
    uint8_t ust[24];
    uint8_t ost[24];
    vst[0] = 0; ust[0] = 0; ost[0] = 0;
    int vsp = 0, osp = 0;
    bool expect_val = true;
    auto op_prec = [](uint8_t op) -> int {
        if (op >= 200u) return 11;
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS:                  return 9;
            case TK_SHL:  case TK_SHR:                    return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE:                       return 6;
            case TK_AMP:                                  return 5;
            case TK_CARET:                                return 4;
            case TK_PIPE:                                 return 3;
            case TK_LAND:                                 return 2;
            case TK_LOR:                                  return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        uint8_t op = ost[--osp];
        if (op >= 200u) {
            if (vsp < 1) return false;
            if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
            else if (op == 202u) vst[vsp - 1] = ~vst[vsp - 1];
            else if (op == 203u) { vst[vsp - 1] = (vst[vsp - 1] == 0) ? 1 : 0; ust[vsp - 1] = 0; }
            return true;
        }
        if (vsp < 2) return false;
        int64_t r = vst[--vsp]; uint8_t ru = ust[vsp];
        int64_t l = vst[vsp - 1]; uint8_t lu = ust[vsp - 1];
        uint8_t cu = lu | ru;
        int64_t res = 0; uint8_t res_u = cu;
        switch (op) {
            case TK_PLUS:    res = l + r; break;
            case TK_MINUS:   res = l - r; break;
            case TK_STAR:    res = l * r; break;
            case TK_SLASH:   if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r); break;
            case TK_PERCENT: if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r); break;
            case TK_SHL:     res = (int64_t)((uint64_t)l << ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_SHR:     res = lu ? (int64_t)((uint64_t)l >> ((uint64_t)r & 63u)) : (l >> ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_AMP:     res = l & r; break;
            case TK_CARET:   res = l ^ r; break;
            case TK_PIPE:    res = l | r; break;
            case TK_EQ:      res = (l == r) ? 1 : 0; res_u = 0; break;
            case TK_NE:      res = (l != r) ? 1 : 0; res_u = 0; break;
            case TK_LT:      res = (cu ? ((uint64_t)l <  (uint64_t)r) : (l <  r)) ? 1 : 0; res_u = 0; break;
            case TK_LE:      res = (cu ? ((uint64_t)l <= (uint64_t)r) : (l <= r)) ? 1 : 0; res_u = 0; break;
            case TK_GT:      res = (cu ? ((uint64_t)l >  (uint64_t)r) : (l >  r)) ? 1 : 0; res_u = 0; break;
            case TK_GE:      res = (cu ? ((uint64_t)l >= (uint64_t)r) : (l >= r)) ? 1 : 0; res_u = 0; break;
            case TK_LAND:    res = (l != 0 && r != 0) ? 1 : 0; res_u = 0; break;
            case TK_LOR:     res = (l != 0 || r != 0) ? 1 : 0; res_u = 0; break;
            default: return false;
        }
        vst[vsp - 1] = res;
        ust[vsp - 1] = res_u;
        return true;
    };
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (expect_val) {
            if (k == TK_INT) {
                if (vsp >= 24) return false;
                vst[vsp] = (int64_t)__ldg(cts.d_val + p);
                ust[vsp] = (__ldg(cts.d_flags + p) & TF_UNSIGNED) ? 1u : 0u;
                vsp++; expect_val = false;
            } else if (k == TK_CHAR) {
                if (vsp >= 24) return false;
                vst[vsp] = (int64_t)__ldg(cts.d_val + p);
                ust[vsp] = 0u;
                vsp++; expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 24) return false;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 24) return false;
                ost[osp++] = (k == TK_PLUS) ? 200u : (k == TK_MINUS) ? 201u : (k == TK_TILDE) ? 202u : 203u;
            } else if (k == TK_IDENT) {
                uint64_t h = __ldg(cts.d_val + p);
                int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, cts.d_src + __ldg(cts.d_off + p), __ldg(cts.d_len + p));
                if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                    if (vsp >= 24) return false;
                    vst[vsp] = env.syms[sid].val; ust[vsp] = 0u;
                    vsp++; expect_val = false;
                } else return false;
            } else return false;
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                if (osp == 0) return false;
                osp--;
            } else {
                int pr = op_prec(k);
                if (pr <= 0) return false;
                while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                    if (!apply_top()) return false;
                }
                if (osp >= 24) return false;
                ost[osp++] = k; expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
    if (vsp != 1) return false;
    out_val = vst[0];
    return true;
}

__device__ __noinline__ bool par_static_eval_fp(
    const TokenStreamSoA& cts, uint32_t s, uint32_t e, double& out_d)
{
    double vst[24];
    uint8_t ost[24];
    vst[0] = 0.0; ost[0] = 0u;
    int vsp = 0, osp = 0;
    bool expect_val = true;
    auto prec = [](uint8_t op) -> int {
        if (op >= 200u) return 4;
        if (op == 3u || op == 4u) return 3;
        if (op == 1u || op == 2u) return 2;
        return 0;
    };
    auto apply_top = [&]() -> bool {
        uint8_t op = ost[--osp];
        if (op >= 200u) {
            if (vsp < 1) return false;
            if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
            else if (op == 202u) vst[vsp - 1] = (double)(int64_t)vst[vsp - 1];
            else if (op == 203u) vst[vsp - 1] = (double)(float)vst[vsp - 1];
            return true;
        }
        if (vsp < 2) return false;
        double r = vst[--vsp], l = vst[vsp - 1];
        if (op == 1u) vst[vsp - 1] = l + r;
        else if (op == 2u) vst[vsp - 1] = l - r;
        else if (op == 3u) vst[vsp - 1] = l * r;
        else if (op == 4u) { if (r == 0.0) return false; vst[vsp - 1] = l / r; }
        else return false;
        return true;
    };
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (expect_val) {
            if (k == TK_FLOAT) {
                if (vsp >= 24) return false;
                uint64_t bits = __ldg(cts.d_val + p);
                double dv; memcpy(&dv, &bits, 8);
                if (__ldg(cts.d_flags + p) & TF_FLOAT32) dv = (double)(float)dv;
                vst[vsp++] = dv; expect_val = false;
            } else if (k == TK_INT) {
                if (vsp >= 24) return false;
                vst[vsp++] = (double)__ldg(cts.d_val + p); expect_val = false;
            } else if (k == TK_LPAREN) {
                if (p + 2u < e && __ldg(cts.d_kind + p + 2u) == TK_RPAREN) {
                    uint8_t tk1 = __ldg(cts.d_kind + p + 1u);
                    if (tk1 == TK_INT_KW || tk1 == TK_FLOAT_KW || tk1 == TK_DOUBLE) {
                        if (osp >= 24) return false;
                        ost[osp++] = (tk1 == TK_INT_KW) ? 202u : (tk1 == TK_FLOAT_KW) ? 203u : 204u;
                        p += 2u; continue;
                    }
                }
                if (osp >= 24) return false;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS) {
                if (osp >= 24) return false;
                ost[osp++] = (k == TK_PLUS) ? 200u : 201u;
            } else return false;
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                if (osp == 0) return false;
                osp--;
            } else {
                uint8_t mop = (k == TK_PLUS) ? 1u : (k == TK_MINUS) ? 2u : (k == TK_STAR) ? 3u : (k == TK_SLASH) ? 4u : 0u;
                if (mop == 0u) return false;
                int pr = prec(mop);
                while (osp > 0 && ost[osp - 1] != 0u && prec(ost[osp - 1]) >= pr) { if (!apply_top()) return false; }
                if (osp >= 24) return false;
                ost[osp++] = mop; expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
    if (vsp != 1) return false;
    out_d = vst[0];
    return true;
}

__global__ void k_par_local_static_init(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    const DeferredLocalStaticInit* __restrict__ d_items,
    uint32_t n_items)
{
    uint32_t bi = blockIdx.x;
    if (bi >= n_items) return;
    uint32_t tid = threadIdx.x;

    __shared__ uint32_t s_es[2048];
    __shared__ uint32_t s_ee[2048];
    __shared__ uint32_t s_vs[2048];
    __shared__ int32_t  s_idx[2048];
    __shared__ uint32_t s_seen[128]; // 4096-bit duplicate-index guard for designated inits
    __shared__ uint32_t s_nelems;
    __shared__ uint32_t s_fallback;
    __shared__ uint32_t s_has_desig;

    const DeferredLocalStaticInit it = d_items[bi];
    TuEnv& env = d_envs[it.tu_id];
    const TokenStreamSoA& cts = (it.in_pch && pch_ts.d_kind) ? pch_ts : ts;
    const uint8_t*  kinds = cts.d_kind;
    const uint32_t* dm    = cts.d_match;
    const TypeRec& at = env.types[it.decl_tid];
    const TypeRec& et = env.types[at.base];
    bool is_fp   = (et.kind == TY_F32 || et.kind == TY_F64);
    bool is_bool = (et.kind == TY_BOOL);
    uint32_t esz = et.size;
    uint32_t rb  = it.rb_pos;

    if (tid == 0u) {
        s_nelems    = 0u;
        s_fallback  = 0u;
        s_has_desig = 0u;
        uint32_t p = it.brace_pos + 1u;
        while (p < rb) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_DOT || k == TK_LBRACE) { s_fallback = 1u; break; }
            if (k == TK_LBRACK) s_has_desig = 1u;
            if (s_nelems >= 2048u) { s_fallback = 1u; break; }
            uint32_t es = p;
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            if (p > es) {
                s_es[s_nelems] = es;
                s_ee[s_nelems] = p;
                s_nelems++;
            }
            if (p < rb && __ldg(kinds + p) == TK_COMMA) p++;
        }
    }
    if (tid < 128u) s_seen[tid] = 0u;
    __syncthreads();

    if (!s_fallback) {
        // Phase 2a: Parse optional `[idx] =` designators in parallel across all 256 threads!
        for (uint32_t i = tid; i < s_nelems; i += blockDim.x) {
            uint32_t es = s_es[i], ee = s_ee[i];
            if (__ldg(kinds + es) == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + es);
                if (rbr == UINT32_MAX || rbr >= ee || rbr <= es + 1u) {
                    atomicOr(&s_fallback, 1u);
                } else {
                    int64_t iv = 0;
                    if (!par_static_eval_int(cts, env, ts.d_src, es + 1u, rbr, iv) || iv < 0 || iv > 65536LL) {
                        atomicOr(&s_fallback, 1u);
                    } else {
                        s_idx[i] = (int32_t)iv;
                        uint32_t vp = rbr + 1u;
                        if (vp < ee && __ldg(kinds + vp) == TK_ASSIGN) vp++;
                        s_vs[i] = vp;
                    }
                }
            } else {
                s_idx[i] = -1;
                s_vs[i]  = es;
            }
        }
        __syncthreads();

        // Phase 2b: Resolve final element indices & guard against duplicate designated indices!
        if (tid == 0u && !s_fallback) {
            if (s_has_desig && it.arr_len > 4096u) {
                s_fallback = 1u;
            } else {
                uint32_t cur_i = 0u;
                for (uint32_t i = 0u; i < s_nelems; i++) {
                    if (s_idx[i] >= 0) cur_i = (uint32_t)s_idx[i];
                    else s_idx[i] = (int32_t)cur_i;
                    if (s_has_desig && cur_i < 4096u) {
                        uint32_t w = cur_i >> 5, b = 1u << (cur_i & 31u);
                        if (s_seen[w] & b) { s_fallback = 1u; break; }
                        s_seen[w] |= b;
                    }
                    cur_i++;
                }
            }
        }
        __syncthreads();

        // Phase 2c: ALL 256 threads evaluate element values & write to env.data in parallel!
        if (!s_fallback) {
            for (uint32_t i = tid; i < s_nelems; i += blockDim.x) {
                uint32_t val_s = s_vs[i], val_e = s_ee[i];
                uint64_t uv = 0ULL;
                bool ok = false;
                if (is_fp) {
                    double dv = 0.0;
                    if (par_static_eval_fp(cts, val_s, val_e, dv)) {
                        if (et.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; }
                        else memcpy(&uv, &dv, 8);
                        ok = true;
                    }
                } else {
                    int64_t ev = 0;
                    uint32_t es = val_s, ee = val_e;
                    for (int t_iter = 0; t_iter < 32 && es < ee; t_iter++) {
                        while (es + 1u < ee && __ldg(kinds + es) == TK_LPAREN && __ldg(dm + es) == ee - 1u) {
                            es++; ee--;
                        }
                        uint32_t qpos = UINT32_MAX;
                        for (uint32_t q = es; q < ee; ) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                                uint32_t m = __ldg(dm + q);
                                if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                                qpos = UINT32_MAX; break;
                            }
                            if (qk == TK_QUEST) { qpos = q; break; }
                            q++;
                        }
                        if (qpos == UINT32_MAX) {
                            ok = par_static_eval_int(cts, env, ts.d_src, es, ee, ev);
                            break;
                        }
                        uint32_t colpos = UINT32_MAX;
                        int qd = 0;
                        for (uint32_t q = qpos + 1u; q < ee; ) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                                uint32_t m = __ldg(dm + q);
                                if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                                break;
                            }
                            if (qk == TK_QUEST) qd++;
                            else if (qk == TK_COLON) {
                                if (qd == 0) { colpos = q; break; }
                                qd--;
                            }
                            q++;
                        }
                        if (colpos == UINT32_MAX) break;
                        int64_t cv = 0;
                        if (!par_static_eval_int(cts, env, ts.d_src, es, qpos, cv)) break;
                        if (cv != 0) { es = qpos + 1u; ee = colpos; }
                        else         { es = colpos + 1u; }
                    }
                    if (!ok) {
                        double dv = 0.0;
                        if (par_static_eval_fp(cts, val_s, val_e, dv)) { ev = (int64_t)dv; ok = true; }
                    }
                    if (ok) {
                        if (is_bool) ev = (ev != 0) ? 1 : 0;
                        uv = (uint64_t)ev;
                    }
                }
                if (!ok) {
                    atomicOr(&s_fallback, 1u);
                } else {
                    uint32_t idx = (uint32_t)s_idx[i];
                    if (idx < it.arr_len && it.doff + (idx + 1u) * esz <= env.data_cap) {
                        uint8_t* dst = env.data + it.doff + idx * esz;
                        for (uint32_t b = 0; b < esz; b++) dst[b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: Rare exact fallback to serial emit_global_init if any element had non-trivial exprs/relocs!
    if (s_fallback && tid == 0u) {
        uint32_t sz = at.size ? at.size : 8u;
        for (uint32_t z = 0; z < sz && it.doff + z < env.data_cap; z++) env.data[it.doff + z] = 0u;
        TokCursor ec{&cts, it.brace_pos, it.rb_pos + 1u, nullptr};
        emit_global_init(ec, env, it.doff, it.decl_tid, 0, it.ssec, nullptr);
    }
}

// In backend_parse_*.hip
template <bool ENABLE_ASM, bool KERNEL_MODEL>
__global__ __launch_bounds__(64, 10) void k_parse_to_ir(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    FuncScratch* __restrict__ d_scratches,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t sm_cnt,
    uint32_t* __restrict__ d_sm_heavy,
    uint32_t* __restrict__ d_heavy_armed,
    uint32_t par_phase, // 0=skeletons, 1=chunks+bulk, 2=fallback
    ParFuncDesc* __restrict__ d_par_funcs,
    uint32_t n_par_funcs,
    ParChunkResult* __restrict__ d_par_chunks,
    uint32_t n_par_chunks,
    uint32_t* __restrict__ d_job_par_id,
    const uint32_t* __restrict__ d_solo_ids,
    uint32_t n_solo_total,
    uint32_t n_solo_cap,
    uint32_t solo_drain_lim,
    const uint32_t* __restrict__ d_fallback_jids,
    uint32_t n_fallback,
    uint32_t* __restrict__ d_par_sched, // [0]=skel_next [1]=skel_done [2..17]=skel_ready_mask[16] [18]=fb_next [32..32+PAR_MAX_FUNCS-1]=pf_chunk_next
    DeferredLocalStaticInit* __restrict__ d_def_static,
    uint32_t* __restrict__ d_def_static_cnt,
    uint32_t table_mul,
    ParseTraceRec* __restrict__ d_trace = nullptr);

// Kernel D1b: 32-Lane Warp-Parallel Global Post-IR Dead `static inline` Pruning on all cores
// Crushes SQLite (2 TUs, 3017 funcs) from 22.84ms -> <0.5ms and FFmpeg from 13.08ms -> ~1.5ms!
// SymRec::is_referenced bit 2: something that stays in the object file refers to the symbol.
__device__ __forceinline__ bool mark_used(TuEnv& env, uint32_t sid) {
    if (env.syms[sid].is_referenced & 4u) return false;
    return !(atomicOr((uint32_t*)&env.syms[sid].is_referenced, 4u) & 4u);
}
// For each 4 bytes of the data of a file, the static variable that they belong to. Laid out like the data.
__device__ __forceinline__ uint32_t* data_owners(const TuEnv& env, uint32_t* d_owners, const uint8_t* d_data) {
    return d_owners + (size_t)(env.data - d_data) / 4u;
}

// Marks the names in asm outside of functions, before k_post_ir_seed. A generated file can have megabytes of it, so
// `per_file` blocks share the text of each file.
__global__ void k_post_ir_asm_names(const char* __restrict__ d_src, TuEnv* __restrict__ d_envs, uint32_t num_tus, uint32_t per_file) {
    if (blockIdx.x >= num_tus * per_file) return;
    TuEnv& env = d_envs[blockIdx.x / per_file];
    const uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    for (uint32_t k = 0; k < env.num_top_asms && k < MAX_TOP_ASMS; k++) {
        const char* text = env.asm_text + env.top_asm_offs[k];
        const uint32_t len = env.top_asm_lens[k];
        auto in_name = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '$' || c == '.'; };
        for (uint32_t p = blockIdx.x % per_file * blockDim.x + threadIdx.x; p < len; p += blockDim.x * per_file) {
            if (!in_name(text[p]) || (p > 0u && in_name(text[p - 1u]))) continue;
            uint32_t e = p + 1u;
            while (e < len && in_name(text[e])) e++;
            const int32_t s = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(text + p, e - p), text + p, e - p);
            if (s >= 0 && (uint32_t)s < nsyms) mark_used(env, (uint32_t)s);
        }
    }
}

__global__ void k_post_ir_seed(
    uint32_t* __restrict__ d_owners,
    const uint8_t* __restrict__ d_data,
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t fs = d_tus[tu].func_start;
    uint32_t fc = d_tus[tu].func_count;
    TuEnv& env = d_envs[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    // Variables that others can see, and the first owner of every 4 bytes of .data
    uint32_t* owner = data_owners(env, d_owners, d_data);
    const uint32_t words = env.data_size / 4u + 1u;
    for (uint32_t w = tid; w < words && w < env.data_cap / 4u; w += blockDim.x) owner[w] = UINT32_MAX;
    __syncthreads();
    for (uint32_t s = tid; s < nsyms; s += blockDim.x) {
        const SymRec& v = env.syms[s];
        if (v.kind != SYM_VAR || !v.is_defined || v.is_alias) continue;
        if (v.linkage != LINK_STATIC || v.section >= SEC_FIRST_CUSTOM || (v.marks & SM_USED)) mark_used(env, s);
        else if (v.section == SEC_DATA && v.type_id < env.max_types) {
            const uint32_t from = (uint32_t)v.val, to = std::min(from + env.types[v.type_id].size, env.data_size);
            for (uint32_t w = from / 4u; w * 4u < to; w++) owner[w] = s;
        }
    }
    for (uint32_t s = tid; s < nsyms; s += blockDim.x) {
        if (env.syms[s].is_alias && env.syms[s].alias_len > 0) {
            const char* anm = tu_str_ptr(env, d_src, env.syms[s].alias_off);
            uint64_t ah = fnv1a_hash(anm, env.syms[s].alias_len);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, ah, anm, env.syms[s].alias_len);
            if (tsid >= 0 && (uint32_t)tsid < nsyms) {
                atomicOr((uint32_t*)&env.syms[tsid].is_referenced, 4u);
            }
        }
    }
    if (fc == 0) {
        if (tid == 0) env.has_real_asm = (env.num_top_asms > 0) ? 1u : 0u;
        return;
    }
    __syncthreads();
    for (uint32_t i = tid; i < fc; i += blockDim.x) {
        FuncJob& fj = d_jobs[fs + i];
        bool is_root = ((fj.func_flags & 32u) != 0) ||
                       (fj.sym_id < nsyms && (env.syms[fj.sym_id].linkage != LINK_STATIC || (env.syms[fj.sym_id].is_referenced & 6u) != 0));
        if (is_root) fj.func_flags |= 4u;
    }
}

// The variable that has this byte of .data, or UINT32_MAX. With odd sizes and packed structs, two can share the 4 bytes that
// have one entry in the table.
__device__ inline uint32_t owner_of(const TuEnv& env, const uint32_t* owner, uint32_t nsyms, uint32_t at) {
    if (at >= env.data_size) return UINT32_MAX;
    auto has = [&](uint32_t s) {
        const SymRec& v = env.syms[s];
        return v.kind == SYM_VAR && v.is_defined && !v.is_alias && v.section == SEC_DATA && v.type_id < env.max_types && at >= (uint32_t)v.val && at - (uint32_t)v.val < env.types[v.type_id].size;
    };
    const uint32_t s = owner[at / 4u];
    if (s == UINT32_MAX || has(s)) return s;
    for (uint32_t k = 0u; k < nsyms; k++) if (has(k)) return env.syms[k].linkage == LINK_STATIC ? k : UINT32_MAX;
    return UINT32_MAX;
}

// Marks what the data of used variables refers to. A reference in data without a known variable counts.
__global__ void k_post_ir_data(TuEnv* __restrict__ d_envs, uint32_t* __restrict__ d_owners, const uint8_t* __restrict__ d_data, uint32_t num_tus, uint32_t* __restrict__ d_changed) {
    __shared__ uint32_t s_again;
    if (blockIdx.x >= num_tus) return;
    TuEnv& env = d_envs[blockIdx.x];
    const uint32_t nsyms = env.num_syms <= env.max_syms ? env.num_syms : env.max_syms;
    const uint32_t* owner = data_owners(env, d_owners, d_data);
    uint32_t any = 0u;
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0u) s_again = 0u;
        __syncthreads();
        uint32_t found = 0u;
        for (uint32_t k = threadIdx.x; k < env.num_data_relocs; k += blockDim.x) {
            RelocRec& r = env.data_relocs[k];
            if (r.pad) continue;
            const uint32_t from = r.src_sec < SEC_FIRST_CUSTOM ? owner_of(env, owner, nsyms, (uint32_t)r.offset) : UINT32_MAX;
            if (from != UINT32_MAX && !(env.syms[from].is_referenced & 4u)) continue;
            r.pad = 1; // stays
            const uint32_t to = r.target_kind == REL_SYM ? r.target_id : r.target_kind == REL_DATA ? owner_of(env, owner, nsyms, r.target_id) : UINT32_MAX;
            if (to < nsyms && mark_used(env, to)) found = 1u;
        }
        if (found) { atomicOr(&s_again, 1u); any = 1u; }
        __syncthreads();
        if (!s_again) break;
    }
    if (any) atomicOr(d_changed, 1u);
}

// Removes unused static variables from the symbol table, and what they refer to. Their bytes stay.
__global__ void k_post_ir_drop_data(TuEnv* __restrict__ d_envs, uint32_t num_tus) {
    __shared__ uint32_t s_count[256 / 32];
    if (blockIdx.x >= num_tus) return;
    TuEnv& env = d_envs[blockIdx.x];
    const uint32_t tid = threadIdx.x, lane = tid & 31u, w = tid >> 5, warps = blockDim.x >> 5;
    const uint32_t nsyms = env.num_syms <= env.max_syms ? env.num_syms : env.max_syms;
    for (uint32_t s = tid; s < nsyms; s += blockDim.x) {
        SymRec& v = env.syms[s];
        if (v.kind == SYM_VAR && v.is_defined && v.linkage == LINK_STATIC && !v.is_alias && !(v.is_referenced & 4u)) { v.linkage = LINK_LOCAL; v.is_defined = 0; }
    }
    const uint32_t n = env.num_data_relocs;
    uint32_t to = 0u;
    for (uint32_t base = 0u; base < n; base += blockDim.x) {
        RelocRec r{};
        if (base + tid < n) r = env.data_relocs[base + tid];
        const uint32_t keep = __ballot_sync(0xFFFFFFFFu, base + tid < n && r.pad);
        if (lane == 0u) s_count[w] = (uint32_t)__popc(keep);
        __syncthreads(); // all have read their entry before any is written
        uint32_t at = to;
        for (uint32_t k = 0; k < warps; k++) { if (k < w) at += s_count[k]; to += s_count[k]; }
        if (keep >> lane & 1u) { r.pad = 0; env.data_relocs[at + (uint32_t)__popc(keep & ((1u << lane) - 1u))] = r; }
        __syncthreads();
    }
    if (tid == 0u) env.num_data_relocs = to;
}

__global__ void k_post_ir_scan(
    uint32_t* __restrict__ d_owners,
    const uint8_t* __restrict__ d_data,
    const char* __restrict__ d_src,
    TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    uint32_t total_funcs)
{
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t jid = wid; jid < total_funcs; jid += stride) {
        uint32_t fl = d_jobs[jid].func_flags;
        if (!(fl & 4u) || (fl & 8u)) continue;
        uint32_t tu = d_jobs[jid].tu_id;
        TuEnv& env = d_envs[tu];
        uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
        bool need_remap = false;
        uint32_t can_tu = tu, pch_ns = 0u;
        if ((fl & 512u) && d_icf_canon && d_icf_ok) {
            uint32_t cid = d_icf_canon[jid];
            if (cid < total_funcs && d_icf_ok[cid] == 2u) {
                need_remap = true;
                can_tu = d_jobs[cid].tu_id;
                int32_t pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[tu] : -1;
                pch_ns = (pid >= 0) ? d_pch_envs[pid].num_syms : 0u;
            }
        }
        const IrFuncMeta fm = d_meta[jid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        uint32_t my_asm = 0u;
        for (uint32_t k = lane; k < fm.ir_len; k += 32u) {
            const IrOp o = ops[k];
            if (o.op == IR_INLINE_ASM) my_asm = 1u;
            if (ir_refs_sym(o.op, o.r2)) {
                uint32_t tsid = (uint32_t)o.imm;
                if (need_remap && tsid >= pch_ns) {
                    int32_t dsid = icf_remap_sym(d_envs[can_tu], env, d_src, tsid);
                    if (dsid < 0) continue;
                    tsid = (uint32_t)dsid;
                }
                if (tsid < nsyms) mark_used(env, tsid);
            } else if (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_DATA && o.imm < env.data_size) {
                const uint32_t v = owner_of(env, data_owners(env, d_owners, d_data), nsyms, (uint32_t)o.imm);
                if (v < nsyms) mark_used(env, v);
            }
        }
        bool any_asm = (__ballot_sync(0xFFFFFFFFu, my_asm != 0u) != 0u);
        if (lane == 0u) {
            d_jobs[jid].func_flags = fl | 8u | (any_asm ? 64u : 0u);
        }
    }
}

__global__ void k_post_ir_mark(
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_changed)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if (fj.func_flags & 4u) return;
    const TuEnv& env = d_envs[fj.tu_id];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    if (fj.sym_id < nsyms && (env.syms[fj.sym_id].is_referenced & 4u)) {
        fj.func_flags |= 4u;
        atomicOr(d_changed, 1u);
    }
}

__global__ void k_post_ir_finalize(
    const TuDesc* __restrict__ d_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t fs = d_tus[tu].func_start;
    uint32_t fc = d_tus[tu].func_count;
    TuEnv& env = d_envs[tu];
    if (fc == 0) return;
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    __shared__ uint32_t s_live_asm;
    if (tid == 0) s_live_asm = 0;
    __syncthreads();
    uint32_t my_asm = 0;
    for (uint32_t i = tid; i < fc; i += blockDim.x) {
        FuncJob& fj = d_jobs[fs + i];
        if (!(fj.func_flags & 4u)) {
            fj.func_flags |= 16u;
            if (!(fj.func_flags & 1024u)) d_meta[fs + i].ir_len = 0; // keep IR alive if live ICF dup needs it!
            if (fj.sym_id < nsyms) {
                env.syms[fj.sym_id].linkage = LINK_LOCAL;
                env.syms[fj.sym_id].is_defined = 0;
            }
        } else if (fj.func_flags & 64u) {
            my_asm++;
            if (fj.sym_id < nsyms) atomicOr((uint32_t*)&env.syms[fj.sym_id].is_referenced, 8u);
        }
    }
    if (my_asm) atomicAdd(&s_live_asm, my_asm);
    __syncthreads();
    if (tid == 0) {
        if (env.num_top_asms > 0 || s_live_asm > 0) env.has_real_asm = 1u;
        else env.has_real_asm = 0u;
    }
}

// ============================================================
// GPU-Compacted Single-Buffer Mini-GAS Packer (eliminates 49K hipMemcpy + 1.08 GB h_src_wave!)
// ============================================================
struct MiniTuCounts {
    uint32_t n_funcs;
    uint32_t n_aliases;
    uint32_t n_ops;
    uint32_t n_str_bytes;
    uint32_t n_asm_bytes;
    uint32_t n_top_asm_bytes;
};

__device__ __forceinline__ void mini_sym_name_slice(
    const TuEnv& env, const char* d_src, uint32_t sid, const char*& ptr, uint32_t& len)
{
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    if (sid >= nsyms) { ptr = "__hip_cc_unk"; len = 11; return; }
    const SymRec& s = env.syms[sid];
    if (s.asm_name_len > 0) { ptr = tu_str_ptr(env, d_src, s.asm_name_off); len = s.asm_name_len; return; }
    ptr = tu_str_ptr(env, d_src, s.name_off);
    len = s.name_len;
}

// Counts the files of the wave that contain asm
// Eliminates 945KB h_envs_post D2H on non-kernel builds (FFmpeg, SQLite, zlib, single_c99)!
__global__ void k_check_real_asm(
    const TuEnv* __restrict__ d_envs,
    uint32_t num_tus,
    uint32_t* __restrict__ d_flags)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t h = d_envs[tu].has_real_asm;
    if (h == 1u) atomicAdd(d_flags, 1u);
}

// Block-Parallel Coalesced Mini-GAS Count (one block of 256 threads per file)
// Eliminates ~80ms/wave uncoalesced 1-thread-per-TU SymRec scan across 40,000 syms/TU!
__global__ void k_mini_gas_count(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus,
    MiniTuCounts* __restrict__ d_cnts)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;
    const TuEnv& env = d_envs[tu];
    if (env.has_real_asm != 1u) {
        if (tid == 0u) d_cnts[tu] = MiniTuCounts{0, 0, 0, 0, 0, 0};
        return;
    }

    __shared__ uint32_t s_tot[6];
    if (tid < 6u) s_tot[tid] = 0u;
    __syncthreads();

    if (tid == 0u) {
        uint32_t top_b = 0u;
        for (uint32_t k = 0; k < env.num_top_asms && k < 64u; k++) top_b += env.top_asm_lens[k];
        s_tot[5] = top_b;
        s_tot[4] = top_b;
    }

    const TuDesc& td = d_tus[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t ncs   = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : 0u;

    uint32_t lf = 0u, la = 0u, lops = 0u, lstr = 0u, lasm = 0u;

    for (uint32_t j = tid; j < td.func_count; j += 256u) {
        uint32_t gidx = td.func_start + j;
        const FuncJob& fj = d_jobs[gidx];
        if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;
        lf++;
        const char* p; uint32_t l;
        mini_sym_name_slice(env, d_src, fj.sym_id, p, l);
        lstr += l;
        if (fj.sym_id < nsyms) {
            uint8_t sec = env.syms[fj.sym_id].section;
            if (sec >= SEC_FIRST_CUSTOM && (uint32_t)(sec - SEC_FIRST_CUSTOM) < ncs) {
                lstr += env.custom_secs[sec - SEC_FIRST_CUSTOM].name_len;
            }
        }
        const IrFuncMeta& fm = d_meta[gidx];
        lops += fm.ir_len;
        const IrOp* ops = d_ir_arena + fm.ir_off;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp& o = ops[k];
            if (ir_refs_sym(o.op, o.r2)) {
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                lstr += l;
            } else if (o.op == IR_CLABEL) {
                lstr += (uint32_t)(o.imm >> 32);
            } else if (o.op == IR_INLINE_ASM) {
                lasm += (uint32_t)(o.imm >> 32);
            }
        }
    }

    // Coalesced 256-thread scan for rare __attribute__((alias)) targeting FJ_HAS_ASM funcs!
    for (uint32_t s = tid; s < nsyms; s += 256u) {
        if (__ldg(&env.syms[s].is_alias) == 0u) continue;
        const SymRec& sym = env.syms[s];
        if (sym.alias_len == 0u) continue;
        const char* anm = tu_str_ptr(env, d_src, sym.alias_off);
        int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(anm, sym.alias_len), anm, sym.alias_len);
        if (tsid >= 0 && (uint32_t)tsid < nsyms && (env.syms[tsid].is_referenced & 8u)) {
            la++;
            const char* p; uint32_t l;
            mini_sym_name_slice(env, d_src, s, p, l);
            lstr += l + sym.alias_len;
        }
    }

    // Warp reduction + SMEM atomicAdd (at most 8 warps -> zero contention!)
    for (int off = 16; off > 0; off >>= 1) {
        lf   += __shfl_down_sync(0xFFFFFFFFu, lf,   off);
        la   += __shfl_down_sync(0xFFFFFFFFu, la,   off);
        lops += __shfl_down_sync(0xFFFFFFFFu, lops, off);
        lstr += __shfl_down_sync(0xFFFFFFFFu, lstr, off);
        lasm += __shfl_down_sync(0xFFFFFFFFu, lasm, off);
    }
    if (lane == 0u) {
        if (lf)   atomicAdd(&s_tot[0], lf);
        if (la)   atomicAdd(&s_tot[1], la);
        if (lops) atomicAdd(&s_tot[2], lops);
        if (lstr) atomicAdd(&s_tot[3], lstr);
        if (lasm) atomicAdd(&s_tot[4], lasm);
    }
    __syncthreads();
    if (tid == 0u) {
        d_cnts[tu] = MiniTuCounts{s_tot[0], s_tot[1], s_tot[2], s_tot[3], s_tot[4], s_tot[5]};
    }
}

// Block-Parallel Coalesced Mini-GAS Pack (one block of 256 threads per file)
__global__ void k_mini_gas_pack(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus,
    const MiniTuCounts* __restrict__ d_offs,
    host_asm::MiniFuncDesc* __restrict__ d_funcs,
    host_asm::MiniAliasDesc* __restrict__ d_aliases,
    IrOp* __restrict__ d_ops,
    char* __restrict__ d_strs,
    char* __restrict__ d_asms)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    const TuEnv& env = d_envs[tu];
    if (env.has_real_asm != 1u) return;

    __shared__ uint32_t s_pos[5]; // 0=fpos, 1=apos, 2=opos, 3=spos, 4=mpos
    for (uint32_t k = 0, mpos = d_offs[tu].n_asm_bytes; k < env.num_top_asms && k < 64u; k++) { // the text of asm outside of functions comes first
        const uint32_t aoff = env.top_asm_offs[k], alen = env.top_asm_lens[k];
        if (aoff + alen <= env.asm_text_cap) for (uint32_t i = tid; i < alen; i += blockDim.x) d_asms[mpos + i] = env.asm_text[aoff + i];
        mpos += alen;
    }
    if (tid == 0u) {
        s_pos[0] = d_offs[tu].n_funcs;
        s_pos[1] = d_offs[tu].n_aliases;
        s_pos[2] = d_offs[tu].n_ops;
        s_pos[3] = d_offs[tu].n_str_bytes;
        uint32_t mpos = d_offs[tu].n_asm_bytes;
        for (uint32_t k = 0; k < env.num_top_asms && k < 64u; k++) mpos += env.top_asm_lens[k];
        s_pos[4] = mpos;
    }
    __syncthreads();

    const TuDesc& td = d_tus[tu];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    uint32_t ncs   = (env.custom_secs && env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : 0u;

    for (uint32_t j = tid; j < td.func_count; j += 256u) {
        uint32_t gidx = td.func_start + j;
        const FuncJob& fj = d_jobs[gidx];
        if ((fj.func_flags & 16u) || !(fj.func_flags & 64u)) continue;

        const char* fn_p; uint32_t fn_l;
        mini_sym_name_slice(env, d_src, fj.sym_id, fn_p, fn_l);
        uint32_t sc_len = 0;
        const char* sc_p = nullptr;
        uint8_t link = LINK_STATIC, weak = 0;
        if (fj.sym_id < nsyms) {
            const SymRec& fs = env.syms[fj.sym_id];
            link = fs.linkage;
            weak = fs.is_weak;
            if (fs.section >= SEC_FIRST_CUSTOM && (uint32_t)(fs.section - SEC_FIRST_CUSTOM) < ncs) {
                const CustomSecRec& cs = env.custom_secs[fs.section - SEC_FIRST_CUSTOM];
                sc_len = cs.name_len;
                sc_p = tu_str_ptr(env, d_src, cs.name_off);
            }
        }

        const IrFuncMeta& fm = d_meta[gidx];
        const IrOp* src_ops = d_ir_arena + fm.ir_off;
        uint32_t need_str = fn_l + sc_len;
        uint32_t need_asm = 0u;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            const IrOp& o = src_ops[k];
            if (ir_refs_sym(o.op, o.r2)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                need_str += l;
            } else if (o.op == IR_CLABEL) {
                need_str += (uint32_t)(o.imm >> 32);
            } else if (o.op == IR_INLINE_ASM) {
                need_asm += (uint32_t)(o.imm >> 32);
            }
        }

        uint32_t my_fpos = atomicAdd(&s_pos[0], 1u);
        uint32_t my_opos = (fm.ir_len > 0u) ? atomicAdd(&s_pos[2], fm.ir_len) : d_offs[tu].n_ops;
        uint32_t my_spos = (need_str > 0u)  ? atomicAdd(&s_pos[3], need_str)  : d_offs[tu].n_str_bytes;
        uint32_t my_mpos = (need_asm > 0u)  ? atomicAdd(&s_pos[4], need_asm)  : d_offs[tu].n_asm_bytes;

        auto push_str = [&](const char* src, uint32_t len) -> uint32_t {
            uint32_t o = my_spos;
            for (uint32_t i = 0; i < len; i++) d_strs[my_spos + i] = src[i];
            my_spos += len;
            return o;
        };

        uint32_t nm_off = push_str(fn_p, fn_l);
        uint32_t sc_off = (sc_len > 0u) ? push_str(sc_p, sc_len) : 0u;

        uint32_t op_start = my_opos;
        for (uint32_t k = 0; k < fm.ir_len; k++) {
            IrOp o = src_ops[k];
            if (ir_refs_sym(o.op, o.r2)) {
                const char* p; uint32_t l;
                mini_sym_name_slice(env, d_src, (uint32_t)o.imm, p, l);
                uint32_t so = push_str(p, l);
                o.imm = ((uint64_t)l << 32) | (uint64_t)so;
            } else if (o.op == IR_CLABEL) {
                uint32_t loff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t llen = (uint32_t)(o.imm >> 32);
                uint32_t so = push_str(tu_str_ptr(env, d_src, loff), llen);
                o.imm = ((uint64_t)llen << 32) | (uint64_t)so;
            } else if (o.op == IR_INLINE_ASM) {
                uint32_t aoff = (uint32_t)(o.imm & 0xFFFFFFFFULL);
                uint32_t alen = (uint32_t)(o.imm >> 32);
                uint32_t mo = my_mpos;
                if (aoff + alen <= env.asm_text_cap) {
                    for (uint32_t i = 0; i < alen; i++) d_asms[my_mpos + i] = env.asm_text[aoff + i];
                }
                my_mpos += alen;
                o.imm = ((uint64_t)alen << 32) | (uint64_t)mo;
            }
            d_ops[my_opos++] = o;
        }

        host_asm::MiniFuncDesc fd{};
        fd.sym_id           = fj.sym_id;
        fd.name_off         = nm_off;
        fd.name_len         = fn_l;
        fd.sec_off          = sc_off;
        fd.sec_len          = sc_len;
        fd.op_off           = op_start;
        fd.op_len           = fm.ir_len;
        fd.linkage          = link;
        fd.is_weak          = weak;
        fd.used_callee_mask = fm.used_callee_mask;
        for (uint32_t r = 0; r < NUM_CALLEE_SAVED; r++) fd.callee_slot[r] = fm.callee_slot[r];
        d_funcs[my_fpos] = fd;
    }

    for (uint32_t s = tid; s < nsyms; s += 256u) {
        if (__ldg(&env.syms[s].is_alias) == 0u) continue;
        const SymRec& sym = env.syms[s];
        if (sym.alias_len == 0u) continue;
        const char* anm = tu_str_ptr(env, d_src, sym.alias_off);
        int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, fnv1a_hash(anm, sym.alias_len), anm, sym.alias_len);
        if (tsid >= 0 && (uint32_t)tsid < nsyms && (env.syms[tsid].is_referenced & 8u)) {
            const char* p; uint32_t l;
            mini_sym_name_slice(env, d_src, s, p, l);
            uint32_t my_apos = atomicAdd(&s_pos[1], 1u);
            uint32_t my_spos = atomicAdd(&s_pos[3], l + sym.alias_len);
            uint32_t no = my_spos;
            for (uint32_t i = 0; i < l; i++) d_strs[my_spos + i] = p[i];
            my_spos += l;
            uint32_t to = my_spos;
            for (uint32_t i = 0; i < sym.alias_len; i++) d_strs[my_spos + i] = anm[i];
            d_aliases[my_apos] = host_asm::MiniAliasDesc{no, l, to, sym.alias_len, sym.linkage, sym.is_weak, 0};
        }
    }
}

// ============================================================
// Persistent Grow-on-Demand VRAM Pool across Multi-Wave Builds
// (Eliminates 32 hipMalloc + 32 hipFree calls per wave!)
// ============================================================
struct DevBuf {
    void*  ptr = nullptr;
    size_t cap = 0;

    template <typename T>
    T* ensure(size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) HIP_CHECK(hipFree(ptr));
            HIP_CHECK(hipMalloc(&ptr, bytes));
            cap = bytes;
            // To find what is read before it is written: the leftovers of other programs that are there otherwise are often zeros.
            static const bool poison = getenv("HIP_CC_POISON") != nullptr;
            if (poison) HIP_CHECK(hipMemset(ptr, 0x5B, bytes));
        }
        return (T*)ptr;
    }
    void release() {
        if (ptr) { hipFree(ptr); ptr = nullptr; cap = 0; }
    }
};

struct BackendPool {
    DevBuf types, fields, params, syms, shash, thash;
    DevBuf rodata, data, drelocs, synth, envs;
    DevBuf csecs, cdata, asm_text;
    DevBuf raw_jobs, fcnt, foff, decl_scratches, deferred_decls, deferred_structs, deferred_inits;
    DevBuf def_claimed, live_def_idx, slow_structs, pend_a, pend_b;
    DevBuf top_asm_room, pre_items, pre_cnts, pre_next, pre_seg_n, pre_seg_parts, pre_parts, pre_place, pre_part_n, pre_part_first, pre_raw, pre_packed, pre_use_n, pre_use_first, pre_win_n, pre_file_windows, pre_file_of, ao_base, ao_info, ao_names, ao_heads, ao_bloom, ao_counts, ao_packs, ao_progress, ao_rest, place_keys, place_vals, long_strings;
    DevBuf jobs, raw_flat_jobs, job_alive, front_a, front_b, live_cnt, live_off;
    DevBuf keys_in, keys_out, vals_in, vals_out;
    DevBuf ir_arena, meta, bumps, scratches, outgrown, flow_scratch, flow_trace, ir_info, ir_edges, ir_level, data_owners;
    DevBuf ir_to_byte, code_arena, reloc_arena;
    DevBuf elf_out, elf_szs, elf_offs, sym_map, elf_buf, prim_tmp;
    DevBuf mini_cnts, mini_offs, mini_funcs, mini_aliases, mini_ops, mini_strs, mini_asms;
    DevBuf parse_trace, opt_trace, sm_heavy, pch_memo;
    DevBuf par_funcs, par_chunks, job_par_id, par_ctrl, par_fallback, par_sched;
    DevBuf icf_ht, icf_keys, icf_canon, icf_has_dup, icf_ok, icf_fb, icf_stats;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;

    void init_events() {
        if (!ev0) {
            HIP_CHECK(hipEventCreate(&ev0));
        }
        if (!ev1) HIP_CHECK(hipEventCreate(&ev1));
    }

    void release_all() {
        types.release(); fields.release(); params.release(); syms.release();
        shash.release(); thash.release(); rodata.release(); data.release();
        drelocs.release(); synth.release(); envs.release();
        csecs.release(); cdata.release(); asm_text.release();
        raw_jobs.release(); fcnt.release(); foff.release(); decl_scratches.release();
        deferred_decls.release(); deferred_structs.release(); deferred_inits.release();
        def_claimed.release(); live_def_idx.release(); slow_structs.release(); pend_a.release(); pend_b.release();
        top_asm_room.release(); for (DevBuf* b : {&ao_base, &ao_info, &ao_names, &ao_heads, &ao_bloom, &ao_counts, &ao_packs, &ao_progress, &ao_rest, &place_keys, &place_vals, &long_strings, &pre_next, &pre_seg_n, &pre_seg_parts, &pre_parts, &pre_place, &pre_part_n, &pre_part_first, &pre_raw, &pre_packed, &pre_use_n, &pre_use_first, &pre_win_n, &pre_file_windows, &pre_file_of}) b->release(); pre_items.release(); pre_cnts.release();
        jobs.release(); raw_flat_jobs.release(); job_alive.release();
        front_a.release(); front_b.release(); live_cnt.release(); live_off.release();
        keys_in.release(); keys_out.release(); vals_in.release(); vals_out.release();
        ir_arena.release(); meta.release(); bumps.release(); scratches.release(); flow_scratch.release(); flow_trace.release(); ir_info.release(); ir_edges.release(); ir_level.release(); data_owners.release();
        ir_to_byte.release(); code_arena.release(); reloc_arena.release();
        elf_out.release(); elf_szs.release(); elf_offs.release();
        sym_map.release(); elf_buf.release(); prim_tmp.release();
        mini_cnts.release(); mini_offs.release(); mini_funcs.release();
        mini_aliases.release(); mini_ops.release(); mini_strs.release(); mini_asms.release();
        parse_trace.release(); opt_trace.release(); sm_heavy.release(); pch_memo.release();
        par_funcs.release(); par_chunks.release(); job_par_id.release();
        par_ctrl.release(); par_fallback.release(); par_sched.release();
        icf_ht.release(); icf_keys.release(); icf_canon.release();
        icf_has_dup.release(); icf_ok.release(); icf_fb.release(); icf_stats.release();
        if (ev0) { hipEventDestroy(ev0); ev0 = nullptr; }
        if (ev1) { hipEventDestroy(ev1); ev1 = nullptr; }
    }
};

static BackendPool g_backend_pool;

void gpu_release_backend_pool() {
    g_backend_pool.release_all();
    ir_optimize_flat_release();
}

static const char* const TU_TABLE_NAMES[TBL_COUNT] = {
    "types", "struct fields", "parameters", "symbols", "read-only data", "data", "data relocations", "generated names", "asm text", "functions", "IR operations", "bytes of code", "relocations", "nested code levels", "entries of a function", "function declarations"
};

// Capacity multiplier per TuTable, raised for the tables that turned out too small.
struct TableScale {
    // The IR, code and relocation buffers are shared by the whole batch and already large.
    static constexpr uint32_t MAX_STACK = 4u;
    static uint32_t max_of(uint32_t t) { return t == TBL_STACK ? MAX_STACK : (t >= TBL_IR && t < TBL_FUNC) ? 8u : 64u; }
    uint32_t mul[TBL_COUNT];
    float need[TBL_COUNT] = {}; // of the last try, see tu_table_needs()
    TableScale() { for (uint32_t& m : mul) m = 1u; }
    // Returns the name of a table that is already at its maximum, or nullptr.
    const char* grow(uint32_t full) {
        for (uint32_t t = 0; t < TBL_COUNT; t++) {
            if (!(full & (1u << t))) continue;
            if (mul[t] >= max_of(t)) return TU_TABLE_NAMES[t];
            const uint32_t old = mul[t];
            mul[t] *= (t >= TBL_IR && t < TBL_FUNC) ? 2u : 4u;
            while ((float)mul[t] < (float)old * need[t] && mul[t] < max_of(t)) mul[t] *= 2u; // each try costs a whole pass
        }
        return nullptr;
    }
    void trace(const char* what, uint32_t full) {
        const TableScale& s = *this; float need[TBL_COUNT];
        for (uint32_t t = 0; t < TBL_COUNT; t++) { need[t] = s.need[t]; this->need[t] = 0.0f; }
        if (!getenv("HIP_CC_TRACE")) return;
        for (uint32_t t = 0; t < TBL_COUNT; t++)
            if (full & (1u << t)) fprintf(stderr, "[TRACE] %s: table of %s was full (needs %.1f times as much), retrying with x%u\n", what, TU_TABLE_NAMES[t], need[t], mul[t]);
    }
};

// A daemon compiles many similar batches. One starts with the sizes that were enough for an earlier batch of the same
// kind, because finding out again that a table is too small costs a second pass.
struct ScaleMemory {
    struct Entry { uint32_t kind, count; TableScale scale; };
    std::vector<Entry> known;
    // Only for at most as many files as that batch had: the tables are per file, and these are known to fit in memory.
    TableScale start(uint32_t kind, uint32_t count) const {
        for (const Entry& e : known) if (e.kind == kind && count <= e.count) return e.scale;
        return {};
    }
    void keep(uint32_t kind, uint32_t count, TableScale scale) {
        // Deep nesting and huge functions are rare, and these two sizes leave fewer cores to work with.
        scale.mul[TBL_STACK] = scale.mul[TBL_FUNC] = 1u;
        if (std::all_of(scale.mul, scale.mul + TBL_COUNT, [](uint32_t m) { return m == 1u; })) return;
        for (Entry& e : known) if (e.kind == kind) {
            bool more = false;
            for (uint32_t t = 0; t < TBL_COUNT; t++) more |= scale.mul[t] > e.scale.mul[t];
            if (count >= e.count || more) e = {kind, count, scale};
            return;
        }
        known.push_back({kind, count, scale});
    }
};

// Lays out all deferred structs, one level of by-value nesting per pass: a struct is ready once
// everything it holds was finished by an earlier pass. `d_cnt` needs two counters.
static void layout_all_deferred_structs(
    BackendPool& P, const TokenStreamSoA& ts, DeferredStructDef* d_defs, uint32_t* d_def_cnt, uint32_t max_defs, TuEnv* d_envs, DeclScratch* d_scratch, uint32_t scratches,
    uint32_t* d_cnt, uint32_t first_blocks, uint32_t sm_cnt, uint32_t& passes, uint32_t& first_rem)
{
    uint32_t* d_in  = P.pend_a.ensure<uint32_t>(max_defs);
    uint32_t* d_out = P.pend_b.ensure<uint32_t>(max_defs);
    uint32_t cnt[2] = {}; // structs without a size, and those of them whose members are not read yet
    auto read_pending = [&]() -> uint32_t {
        HIP_CHECK(hipMemcpy(cnt, d_cnt, sizeof(cnt), hipMemcpyDeviceToHost));
        return (cnt[0] < max_defs) ? cnt[0] : max_defs;
    };
    auto count_defs = [&]() -> uint32_t {
        uint32_t n = 0u;
        HIP_CHECK(hipMemcpy(&n, d_def_cnt, sizeof(n), hipMemcpyDeviceToHost));
        return std::min(n, max_defs);
    };
    HIP_CHECK(hipMemsetAsync(d_cnt, 0, sizeof(cnt)));
    k_layout_deferred_structs<<<first_blocks, 128>>>(
        d_defs, d_def_cnt, max_defs, d_envs, 2u, 0u, d_in, d_cnt);
    uint32_t pend = first_rem = read_pending();
    uint32_t known = cnt[1] ? count_defs() : 0u;
    passes = 1u;
    // Tags repeat after 254 passes, which can hide a finished struct for one pass; two passes
    // without progress mean the rest contain themselves, which only invalid code can do.
    for (uint32_t tag = 3u, stuck = 0u, waiting = cnt[1]; pend > 0u; tag = (tag < 255u) ? tag + 1u : 2u) {
        const bool force = (stuck == 2u);
        if (waiting) {
            k_read_waiting_structs<<<std::min(pend, scratches), 1>>>(ts, d_defs, d_in, pend, d_def_cnt, max_defs, d_envs, d_scratch, force ? 1u : 0u);
            const uint32_t now = count_defs(); // unnamed structs in them that have to wait for others are new in the table
            if (now > known) {
                std::vector<uint32_t> added(now - known);
                for (uint32_t i = 0; i < added.size(); i++) added[i] = known + i;
                HIP_CHECK(hipMemcpy(d_in + pend, added.data(), sizeof(uint32_t) * added.size(), hipMemcpyHostToDevice));
                pend += now - known; known = now;
            }
        }
        HIP_CHECK(hipMemsetAsync(d_cnt, 0, sizeof(cnt)));
        uint32_t blocks = (pend + 127u) / 128u;
        if (blocks > sm_cnt * 4u) blocks = sm_cnt * 4u;
        k_layout_deferred_structs_list<<<blocks, 128>>>(
            d_defs, d_in, pend, max_defs, d_envs, tag, force ? 1u : 0u, d_out, d_cnt);
        passes++;
        if (force) break;
        const uint32_t left = read_pending();
        stuck   = (left == pend && cnt[1] == waiting) ? stuck + 1u : 0u;
        waiting = cnt[1];
        pend    = left;
        std::swap(d_in, d_out);
    }
}

// Declares most names of the files, see gpu_decl_any_order.hpp. r: without the tables that only this needs
static void declare_in_any_order(BackendPool& P, AoRun r, const FileItems& f, uint32_t workers, uint32_t& items, uint32_t& rounds) {
    const uint32_t chunks = r.n_chunks = f.n_windows;
    items = f.n_items;
    r.items = f.items; r.base = f.base; r.cnts = f.cnts; r.file_of = f.file_of; r.file_chunks = f.file_windows;
    if (!items) return;
    r.info     = P.ao_info.ensure<AoItem>(items);
    r.names    = P.ao_names.ensure<AoName>((size_t)items * 2u);
    r.heads    = P.ao_heads.ensure<int32_t>((size_t)r.n_files * 2u * AO_HEADS);
    r.bloom    = P.ao_bloom.ensure<uint32_t>((size_t)r.n_files * AO_BLOOM_WORDS);
    r.counts   = P.ao_counts.ensure<AoCounts>(chunks);
    r.packs    = P.ao_packs.ensure<AoPacks>(r.n_files);
    r.rest     = P.ao_rest.ensure<uint32_t>(items);
    r.progress = P.ao_progress.ensure<uint32_t>(4u);
    HIP_CHECK(hipMemsetAsync(r.heads, 0xFF, sizeof(int32_t) * r.n_files * 2u * AO_HEADS));
    HIP_CHECK(hipMemsetAsync(r.bloom, 0, sizeof(uint32_t) * r.n_files * AO_BLOOM_WORDS));
    const uint32_t settle = (r.n_files + 63u) / 64u;
    k_ao_enter<<<chunks, 32>>>(r);
    k_ao_classify<<<chunks, 32>>>(r);
    k_ao_offsets<<<r.n_files, 32>>>(r);
    k_ao_tags<<<chunks, 32>>>(r);
    k_ao_settle<<<settle, 64>>>(r, 0u);
    for (rounds = 0u; rounds < AO_MAX_ROUNDS;) {
        HIP_CHECK(hipMemsetAsync(r.progress, 0, sizeof(uint32_t) * 4u));
        k_ao_round<<<chunks, 32>>>(r, rounds++);
        k_ao_settle<<<settle, 64>>>(r, 0u);
        uint32_t now[2];
        HIP_CHECK(hipMemcpy(now, r.progress, sizeof(now), hipMemcpyDeviceToHost));
        if (!now[0] || !now[1]) break;
    }
    k_ao_list<<<chunks, 32>>>(r);
    uint32_t rest = 0u;
    HIP_CHECK(hipMemcpy(&rest, r.progress + 2, sizeof(rest), hipMemcpyDeviceToHost));
    if (rest) k_ao_rest<<<std::min(rest, workers), 32>>>(r, rest);
    k_ao_finish<<<chunks, 32>>>(r);
    k_ao_settle<<<settle, 64>>>(r, 1u);
}

// Finds the declarations of all files. Each different segment of text is looked at once.
static FileItems find_declarations(BackendPool& P, const TokenStreamSoA& ts, uint32_t num_tus) {
    FileItems f{};
    const SharedText& st = ts.shared;
    const uint32_t cores = (uint32_t)gpu_dev_info().sm_count;
    auto groups = [&](uint32_t n, uint32_t lanes = 256u) { return std::max(1u, std::min(cores * 16u, (n + lanes - 1u) / lanes)); };
    auto sums = [&](const uint32_t* in, uint32_t* out, uint32_t n) {
        size_t bytes = 0;
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n));
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(P.prim_tmp.ensure<uint8_t>(bytes + 16), bytes, in, out, n));
        uint32_t all = 0;
        HIP_CHECK(hipMemcpy(&all, out + n - 1u, sizeof(all), hipMemcpyDeviceToHost));
        return all;
    };
    uint32_t* d_next = P.pre_next.ensure<uint32_t>(4);
    HIP_CHECK(hipMemsetAsync(d_next, 0, 16));
    uint32_t* d_seg_n = P.pre_seg_n.ensure<uint32_t>(st.n_segs + 1u);
    uint32_t* d_seg_parts = P.pre_seg_parts.ensure<uint32_t>(st.n_segs + 1u);
    k_count_parts<<<groups(st.n_segs + 1u), 256>>>(st.d_desc, st.n_segs, d_seg_n);
    const uint32_t n_parts = sums(d_seg_n, d_seg_parts, st.n_segs + 1u);
    PrePart* d_parts = P.pre_parts.ensure<PrePart>(n_parts + 1u);
    uint32_t* d_place = P.pre_place.ensure<uint32_t>(n_parts + 1u);
    uint32_t* d_cnts = P.pre_part_n.ensure<uint32_t>(n_parts + 1u);
    uint32_t* d_first = P.pre_part_first.ensure<uint32_t>(n_parts + 1u);
    PreDeclItem* d_raw = P.pre_raw.ensure<PreDeclItem>((size_t)pre_part_room(ts.total_tokens, n_parts) + 8u);
    HIP_CHECK(hipMemsetAsync(d_cnts + n_parts, 0, sizeof(uint32_t)));
    if (n_parts) {
        k_list_parts<<<groups(st.n_segs), 256>>>(d_seg_parts, st.n_segs, d_parts);
        k_decl_prescan<<<std::min(n_parts, cores * 10u), 32>>>(ts, d_parts, n_parts, d_next, d_raw, d_place, d_cnts);
    }
    const uint32_t different = sums(d_cnts, d_first, n_parts + 1u);
    PreDeclItem* d_packed = P.pre_packed.ensure<PreDeclItem>(different + 1u);
    if (different) k_pack_items<<<std::min(n_parts, cores * 32u), 32>>>(d_raw, d_place, d_cnts, d_first, n_parts, d_packed);

    uint32_t* d_use_n = P.pre_use_n.ensure<uint32_t>(st.n_uses + 1u);
    uint32_t* d_use_first = P.pre_use_first.ensure<uint32_t>(st.n_uses + 1u);
    k_count_uses<<<groups(st.n_uses + 1u), 256>>>(st, d_seg_parts, d_first, d_use_n);
    f.n_items = sums(d_use_n, d_use_first, st.n_uses + 1u);
    uint32_t* d_win_n = P.pre_win_n.ensure<uint32_t>(num_tus + 1u);
    f.file_windows = P.pre_file_windows.ensure<uint32_t>(num_tus + 1u);
    k_count_windows<<<groups(num_tus + 1u), 256>>>(st, d_use_first, num_tus, d_win_n);
    f.n_windows = sums(d_win_n, f.file_windows, num_tus + 1u);
    f.items   = P.pre_items.ensure<PreDeclItem>(f.n_items + 1u);
    f.base    = P.ao_base.ensure<uint32_t>(f.n_windows + 1u);
    f.cnts    = P.pre_cnts.ensure<uint32_t>(f.n_windows + 1u);
    f.file_of = P.pre_file_of.ensure<uint32_t>(f.n_windows + 1u);
    if (!f.n_items) return f;
    k_list_windows<<<std::min(num_tus, cores * 16u), 64>>>(st, d_use_first, f.file_windows, num_tus, f.base, f.cnts, f.file_of);
    k_file_items<<<std::min(f.n_windows, cores * 8u), PRE_WINDOW>>>(st, d_seg_parts, d_first, d_packed, d_use_first, f.base, f.cnts, f.file_of, f.n_windows, f.items, d_next + 1);
    uint32_t* d_room = P.top_asm_room.ensure<uint32_t>(num_tus + 1u);
    HIP_CHECK(hipMemsetAsync(d_room, 0, sizeof(uint32_t) * (num_tus + 1u)));
    k_top_asm_measure<<<f.n_windows, 256>>>(ts, f, d_room, d_room + num_tus);
    HIP_CHECK(hipMemcpy(&f.asm_room, d_room + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(f.kinds, d_next + 1, sizeof(f.kinds), hipMemcpyDeviceToHost));
    return f;
}

// Places the variables that are only noted so far, see INIT_PLACE. n: all records in d_inits
static void place_noted_vars(BackendPool& P, const TokenStreamSoA& ts, DeferredGlobalInit* d_inits, uint32_t n, TuEnv* d_envs, uint32_t num_tus) {
    if (!n) return;
    uint64_t* d_keys = P.place_keys.ensure<uint64_t>((size_t)n * 2u);
    uint32_t* d_vals = P.place_vals.ensure<uint32_t>((size_t)n * 2u);
    k_unplaced_keys<<<(n + 255u) / 256u, 256>>>(d_inits, n, d_envs, d_keys, d_vals);
    size_t bytes = 0;
    HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(nullptr, bytes, d_keys, d_keys + n, d_vals, d_vals + n, n, 0, 48));
    void* d_tmp = P.prim_tmp.ensure<uint8_t>(bytes + 16);
    HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(d_tmp, bytes, d_keys, d_keys + n, d_vals, d_vals + n, n, 0, 48)); // 16 bits are enough for the files
    k_place_vars<<<num_tus, 1>>>(ts, d_inits, d_envs, num_tus, d_keys + n, d_vals + n, n);
}

// Builds the shared headers once; returns the full tables as a TuTable bit mask.
static uint32_t build_multi_pch_once(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms,
    TableScale& scale, bool first)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0) return 0u;
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    HIP_CHECK(hipMalloc(&d_ptus, sizeof(TuDesc) * K));
    HIP_CHECK(hipMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, hipMemcpyHostToDevice));

    double fe_ms = 0.0;
    gpu_run_frontend_pchs(vfs, d_ptus, K, out_pch.pch_ts, fe_ms);

    // Single-slab VRAM allocation for ALL K PCH TuEnvs (per-PCH token average + compact K>=8 sizing!)
    auto ta0 = std::chrono::high_resolution_clock::now();
    uint32_t avg_pch_toks = out_pch.pch_ts.file_tokens / (K ? K : 1u);
    bool small_pch = (avg_pch_toks < 60000u);
    bool wide_pch  = (!small_pch && K >= 8u);
    static ScaleMemory sizes;
    const uint32_t kind = compile_flags * 4u + (small_pch ? 1u : 0u) + (wide_pch ? 2u : 0u);
    if (first) scale = sizes.start(kind, K);
    const uint32_t P_TYPES  = scale.mul[TBL_TYPES] * (small_pch ? 8192  : (wide_pch ? 32768 : 49152));
    const uint32_t P_FIELDS = scale.mul[TBL_FIELDS] * (small_pch ? 16384 : (wide_pch ? 65536 : 98304));
    const uint32_t P_PARAMS = scale.mul[TBL_PARAMS] * (small_pch ? 16384 : (wide_pch ? 65536 : 98304));
    const uint32_t P_SYMS   = scale.mul[TBL_SYMS] * (small_pch ? 8192  : (wide_pch ? 36864 : 49152));
    const uint32_t P_RODATA = scale.mul[TBL_RODATA] * (small_pch ? (64 * 1024) : (256 * 1024));
    const uint32_t P_DATA   = scale.mul[TBL_DATA] * (small_pch ? (64 * 1024) : (256 * 1024));
    const uint32_t P_DRELOC = scale.mul[TBL_DRELOCS] * (small_pch ? 2048  : 8192);
    const uint32_t P_SYNTH  = scale.mul[TBL_SYNTH] * (small_pch ? (16 * 1024) : (64 * 1024));
    const uint32_t P_ASMTXT = scale.mul[TBL_ASM] * (small_pch ? (16 * 1024) : (64 * 1024));
    const uint32_t P_JOBS   = scale.mul[TBL_JOBS] * (small_pch ? 4096  : (wide_pch ? 20480 : 24576));

    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    size_t off_types   = 0;
    size_t off_fields  = align256(off_types   + sizeof(TypeRec) * K * P_TYPES);
    size_t off_params  = align256(off_fields  + sizeof(FieldRec) * K * P_FIELDS);
    size_t off_rodata  = align256(off_params  + sizeof(FuncParamRec) * K * P_PARAMS);
    size_t off_drelocs = align256(off_rodata  + (size_t)K * P_RODATA);
    size_t off_synth   = align256(off_drelocs + sizeof(RelocRec) * K * P_DRELOC);
    size_t off_csecs   = align256(off_synth   + (size_t)K * P_SYNTH);
    size_t off_cdata   = align256(off_csecs   + sizeof(CustomSecRec) * K * MAX_CUSTOM_SECS_TU);
    size_t off_asmtxt  = align256(off_cdata   + sizeof(CustomDataItem) * K * MAX_CDATA_ITEMS_TU);
    size_t off_envs    = align256(off_asmtxt  + (size_t)K * P_ASMTXT);
    size_t off_jobs    = align256(off_envs    + sizeof(TuEnv) * K);
    // Group 0xFF-initialized hash tables contiguously -> ONE hipMemsetAsync!
    size_t off_shash   = align256(off_jobs    + sizeof(FuncJob) * K * P_JOBS);
    size_t off_thash   = align256(off_shash   + sizeof(int32_t) * K * TU_SYM_HASH_CAP);
    size_t end_ff      = align256(off_thash   + sizeof(int32_t) * K * TU_SYM_HASH_CAP);
    // Group 0x00-initialized slabs contiguously -> ONE hipMemsetAsync!
    size_t off_data    = end_ff;
    size_t off_syms    = align256(off_data    + (size_t)K * P_DATA);
    size_t off_fcnt    = align256(off_syms    + sizeof(SymRec) * K * P_SYMS);
    size_t total_slab  = align256(off_fcnt    + sizeof(uint32_t) * K);

    uint8_t* d_slab = nullptr;
    HIP_CHECK(hipMalloc(&d_slab, total_slab));
    out_pch.d_slab_types   = d_slab + off_types;
    out_pch.d_slab_fields  = d_slab + off_fields;
    out_pch.d_slab_params  = d_slab + off_params;
    out_pch.d_slab_rodata  = d_slab + off_rodata;
    out_pch.d_slab_drelocs = d_slab + off_drelocs;
    out_pch.d_slab_synth   = d_slab + off_synth;
    out_pch.d_slab_csecs   = d_slab + off_csecs;
    out_pch.d_slab_cdata   = d_slab + off_cdata;
    out_pch.d_slab_asmtxt  = d_slab + off_asmtxt;
    out_pch.d_pch_envs     = d_slab + off_envs;
    out_pch.d_pch_raw_jobs = d_slab + off_jobs;
    out_pch.d_slab_shash   = d_slab + off_shash;
    out_pch.d_slab_thash   = d_slab + off_thash;
    out_pch.d_slab_data    = d_slab + off_data;
    out_pch.d_slab_syms    = d_slab + off_syms;
    out_pch.d_pch_fcnt     = (uint32_t*)(d_slab + off_fcnt);

    HIP_CHECK(hipMemsetAsync(d_slab + off_shash, 0xFF, end_ff - off_shash));
    HIP_CHECK(hipMemsetAsync(d_slab + off_data,  0x00, total_slab - off_data));

    std::vector<TuEnv> hp(K);
    for (uint32_t k = 0; k < K; k++) {
        TuEnv& e = hp[k];
        memset(&e, 0, sizeof(e));
        e.types           = (TypeRec*)out_pch.d_slab_types     + (size_t)k * P_TYPES;   e.max_types       = P_TYPES;
        e.fields          = (FieldRec*)out_pch.d_slab_fields   + (size_t)k * P_FIELDS;  e.max_fields      = P_FIELDS;
        e.params          = (FuncParamRec*)out_pch.d_slab_params + (size_t)k * P_PARAMS; e.max_params     = P_PARAMS;
        e.syms            = (SymRec*)out_pch.d_slab_syms       + (size_t)k * P_SYMS;    e.max_syms        = P_SYMS;
        e.sym_hash        = (int32_t*)out_pch.d_slab_shash     + (size_t)k * TU_SYM_HASH_CAP;
        e.tag_hash        = (int32_t*)out_pch.d_slab_thash     + (size_t)k * TU_SYM_HASH_CAP;
        e.rodata          = (uint8_t*)out_pch.d_slab_rodata    + (size_t)k * P_RODATA;  e.rodata_cap      = P_RODATA;
        e.data            = (uint8_t*)out_pch.d_slab_data      + (size_t)k * P_DATA;    e.data_cap        = P_DATA;
        e.data_relocs     = (RelocRec*)out_pch.d_slab_drelocs  + (size_t)k * P_DRELOC;  e.max_data_relocs = P_DRELOC;
        e.synth_names     = (char*)out_pch.d_slab_synth        + (size_t)k * P_SYNTH;   e.synth_cap       = P_SYNTH;
        e.stack_bytes     = GPU_STACK_BYTES * scale.mul[TBL_STACK];
        e.single_threaded = 1u;
        e.compile_flags   = compile_flags;
        e.custom_secs     = (CustomSecRec*)out_pch.d_slab_csecs  + (size_t)k * MAX_CUSTOM_SECS_TU; e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items     = (CustomDataItem*)out_pch.d_slab_cdata + (size_t)k * MAX_CDATA_ITEMS_TU; e.max_cdata_items = MAX_CDATA_ITEMS_TU;
        e.asm_text        = (char*)out_pch.d_slab_asmtxt       + (size_t)k * P_ASMTXT;  e.asm_text_cap    = P_ASMTXT;
        e.wave_src        = out_pch.pch_ts.d_src;
        e.text            = out_pch.pch_ts.shared;
        e.text_base       = e.text.d_base + (size_t)k * e.text.n_segs;
        e.pch_src         = nullptr; // names are marked at the end, by k_tag_pch_env_offsets
    }
    HIP_CHECK(hipMemcpy(out_pch.d_pch_envs, hp.data(), sizeof(TuEnv) * K, hipMemcpyHostToDevice));

    BackendPool& P = g_backend_pool;
    const uint32_t sm_cnt_p = (uint32_t)gpu_dev_info().sm_count;
    uint32_t p_struct_w = small_pch ? ((sm_cnt_p < 64u) ? sm_cnt_p : 64u) : (sm_cnt_p * 4u);
    uint32_t p_scr_cnt  = (K > p_struct_w) ? K : p_struct_w;
    DeclScratch* d_dscr = P.decl_scratches.ensure<DeclScratch>(p_scr_cnt);
    uint32_t* d_next = P.bumps.ensure<uint32_t>(24); // [8]=tu_next, [9]=def_func_cnt, [10]=def_struct_cnt, [16]=def_struct_next, [17]=def_init_cnt, [18]=def_init_next
    uint32_t max_pch_def = (out_pch.pch_ts.file_tokens / 8u) + 8192u;
    if (max_pch_def > 512u * 1024u) max_pch_def = 512u * 1024u;
    max_pch_def *= scale.mul[TBL_DECLS];
    DeferredFuncDecl* d_pch_def = P.deferred_decls.ensure<DeferredFuncDecl>(max_pch_def);
    uint32_t max_pch_dstr = (out_pch.pch_ts.file_tokens / 16u) + 4096u;
    if (max_pch_dstr > 131072u) max_pch_dstr = 131072u;
    DeferredStructDef* d_pch_dstr = P.deferred_structs.ensure<DeferredStructDef>(max_pch_dstr);
    uint32_t max_pch_dinit = 32768u;
    DeferredGlobalInit* d_pch_dinit = P.deferred_inits.ensure<DeferredGlobalInit>(max_pch_dinit);
    HIP_CHECK(hipMemsetAsync(d_next + 8, 0, sizeof(uint32_t) * 12));
    auto ta1 = std::chrono::high_resolution_clock::now();
    bool tr_p = (getenv("HIP_CC_TRACE") != nullptr);
    hipEvent_t pe0 = nullptr, pe1 = nullptr, pe2 = nullptr, pe3 = nullptr;
    if (tr_p) {
        HIP_CHECK(hipEventCreate(&pe0)); HIP_CHECK(hipEventCreate(&pe1));
        HIP_CHECK(hipEventCreate(&pe2)); HIP_CHECK(hipEventCreate(&pe3));
        HIP_CHECK(hipEventRecord(pe0));
    }
    const FileItems pre = find_declarations(P, out_pch.pch_ts, K);
    AoRun any{};
    any.ts = out_pch.pch_ts; any.n_files = K; any.envs = (TuEnv*)out_pch.d_pch_envs;
    any.jobs = (FuncJob*)out_pch.d_pch_raw_jobs; any.max_jobs = P_JOBS; any.num_jobs = out_pch.d_pch_fcnt;
    any.funcs = d_pch_def; any.num_funcs = d_next + 9; any.max_funcs = max_pch_def;
    any.structs = d_pch_dstr; any.num_structs = d_next + 10; any.max_structs = max_pch_dstr;
    any.inits = d_pch_dinit; any.num_inits = d_next + 17; any.max_inits = max_pch_dinit;
    uint32_t any_items = 0u, any_rounds = 0u;
    declare_in_any_order(P, any, pre, sm_cnt_p * 6u, any_items, any_rounds);
    k_decl_pass<<<K, 32>>>(
        out_pch.pch_ts, d_ptus, nullptr, K, d_next + 8,
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, P_JOBS,
        out_pch.d_pch_fcnt, d_dscr, d_pch_def, d_next + 9, max_pch_def,
        d_pch_dstr, d_next + 10, max_pch_dstr, nullptr,
        d_pch_dinit, d_next + 17, max_pch_dinit, pre);
    if (pre.asm_room) k_top_asm_copy<<<pre.n_windows, 256>>>(out_pch.pch_ts, pre, (TuEnv*)out_pch.d_pch_envs);
    if (tr_p) HIP_CHECK(hipEventRecord(pe1));
    // Phase 3B-Struct: Zero-divergence 1-thread-per-block field parse + iterative SysV AMD64 layout on all cores
    k_decl_deferred_structs<<<p_struct_w, 1>>>(
        out_pch.pch_ts, d_pch_dstr, d_next + 10, max_pch_dstr, d_next + 16,
        (TuEnv*)out_pch.d_pch_envs, d_dscr);
    uint32_t p_passes = 0u, p_rem = 0u; // only the per-file trace reports these
    layout_all_deferred_structs(P, out_pch.pch_ts, d_pch_dstr, d_next + 10, max_pch_dstr, (TuEnv*)out_pch.d_pch_envs, d_dscr, p_scr_cnt,
                                d_next + 20, sm_cnt_p * 2u, sm_cnt_p, p_passes, p_rem);
    k_ao_size_arrays<<<K * 8u, 64>>>(K, (TuEnv*)out_pch.d_pch_envs);
    uint32_t noted = 0u;
    HIP_CHECK(hipMemcpy(&noted, d_next + 17, sizeof(noted), hipMemcpyDeviceToHost));
    place_noted_vars(P, out_pch.pch_ts, d_pch_dinit, std::min(noted, max_pch_dinit), (TuEnv*)out_pch.d_pch_envs, K);
    if (tr_p) HIP_CHECK(hipEventRecord(pe2));
    k_decl_deferred_funcs<<<sm_cnt_p * 16u, 32>>>(
        out_pch.pch_ts, d_pch_def, d_next + 9, max_pch_def,
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, P_JOBS);
    k_decl_deferred_inits<<<sm_cnt_p * 6u, 32>>>(
        out_pch.pch_ts, d_pch_dinit, nullptr, d_next + 17, max_pch_dinit, d_next + 18,
        (TuEnv*)out_pch.d_pch_envs);
    k_clear_sym_hash_ro<<<(K + 63u) / 64u, 64>>>((TuEnv*)out_pch.d_pch_envs, K);
    if (tr_p) {
        HIP_CHECK(hipEventRecord(pe3));
        HIP_CHECK(hipEventSynchronize(pe3));
        float m3a = 0, m3s = 0, m3f = 0;
        HIP_CHECK(hipEventElapsedTime(&m3a, pe0, pe1));
        HIP_CHECK(hipEventElapsedTime(&m3s, pe1, pe2));
        HIP_CHECK(hipEventElapsedTime(&m3f, pe2, pe3));
        double alloc_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();
        uint32_t h_cnts[2] = {};
        HIP_CHECK(hipMemcpy(h_cnts, d_next + 9, sizeof(uint32_t) * 2, hipMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE-PCH-SPLIT] alloc=%.2fms | 3A=%.2fms | 3B-Struct=%.2fms(n=%u) | 3B-Func=%.2fms(n=%u)\n",
                alloc_ms, m3a, m3s, h_cnts[1], m3f, h_cnts[0]);
        fflush(stderr);
        hipEventDestroy(pe0); hipEventDestroy(pe1); hipEventDestroy(pe2); hipEventDestroy(pe3);
    }
    k_tag_pch_env_offsets<<<K, 256>>>(
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, out_pch.d_pch_fcnt, K, P_JOBS);

    std::vector<TuEnv> hp_post(K);
    HIP_CHECK(hipMemcpy(hp_post.data(), out_pch.d_pch_envs, sizeof(TuEnv) * K, hipMemcpyDeviceToHost));
    uint32_t max_syms = 0, full = 0, n_defs = 0;
    HIP_CHECK(hipMemcpy(&n_defs, d_next + 9, sizeof(uint32_t), hipMemcpyDeviceToHost));
    if (n_defs > max_pch_def) full |= 1u << TBL_DECLS;
    for (uint32_t k = 0; k < K; k++) {
        full |= tu_full_tables(hp_post[k]);
        tu_table_needs(hp_post[k], scale.need);
        if (hp_post[k].num_syms > max_syms) max_syms = hp_post[k].num_syms;
    }
    // Defer copying 40-50MB pch_ts.d_src to host until rare Full-GAS fallback actually needs it (0ms on 100% of builds!)
    out_pch.h_pch_src.clear();
    hipFree(d_ptus);

    out_pch.num_pchs     = K;
    out_pch.pch_max_jobs = P_JOBS;
    out_pch.max_pch_syms = max_syms;
    auto t1 = std::chrono::high_resolution_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (getenv("HIP_CC_TRACE")) {
        fprintf(stderr, "[TRACE-PCH] Built %u PCHs in %.2fms (fe=%.2fms, decl=%.2fms, pch_toks=%u, pch_src=%.2fMB, max_syms=%u)\n",
                K, out_ms, fe_ms, out_ms - fe_ms, out_pch.pch_ts.file_tokens, out_pch.pch_ts.src_size / 1048576.0, max_syms);
        fflush(stderr);
    }
    if (!full) sizes.keep(kind, K, scale);
    return full;
}

void gpu_release_multi_pch(GpuPchContext& p) {
    if (p.pch_ts.d_src) hipFree(p.pch_ts.d_src);
    if (p.pch_ts.d_kind) {
        hipFree(p.pch_ts.d_kind); hipFree(p.pch_ts.d_off); hipFree(p.pch_ts.d_len); hipFree(p.pch_ts.d_val);
        hipFree(p.pch_ts.d_flags); hipFree(p.pch_ts.d_match); hipFree(p.pch_ts.d_depth); hipFree(p.pch_ts.d_line);
    }
    if (p.d_slab_types) hipFree(p.d_slab_types);
    p.d_pch_envs = nullptr; p.d_pch_raw_jobs = nullptr; p.d_pch_fcnt = nullptr;
    p.d_slab_types = nullptr; p.d_slab_fields = nullptr; p.d_slab_params = nullptr; p.d_slab_syms = nullptr;
    p.d_slab_shash = nullptr; p.d_slab_thash = nullptr; p.d_slab_rodata = nullptr; p.d_slab_data = nullptr;
    p.d_slab_drelocs = nullptr; p.d_slab_synth = nullptr; p.d_slab_csecs = nullptr; p.d_slab_cdata = nullptr;
    p.d_slab_asmtxt = nullptr;
    p.h_pch_src.clear();
    p.pch_ts = {};
    p.num_pchs = 0;
}

void gpu_build_multi_pch(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms)
{
    TableScale scale;
    bool first = true;
    while (uint32_t full = build_multi_pch_once(vfs, synth_pch_fids, compile_flags, out_pch, out_ms, scale, first)) {
        first = false;
        if (const char* t = scale.grow(full)) {
            fprintf(stderr, "hip-cc: error: shared headers: too many %s\n", t);
            exit(1);
        }
        scale.trace("shared headers", full);
        if (full & (1u << TBL_STACK)) HIP_CHECK(hipDeviceSetLimit(hipLimitStackSize, GPU_STACK_BYTES * scale.mul[TBL_STACK]));
        gpu_release_multi_pch(out_pch);
    }
}

// Finds a live function that has no complete machine code.
__global__ void k_find_failed_func(const FuncJob* d_jobs, uint32_t num_jobs, uint32_t* d_first) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_jobs) return;
    const FuncJob& fj = d_jobs[j];
    if (fj.func_flags & (16u | 64u)) return; // dead (live duplicates already copied its code), or assembled on the host
    if (fj.error_code != 0 || fj.code_len == 0u) atomicMin(d_first, j);
}
struct FailedFunc { uint32_t tu_id, tokens, src_off; int32_t error_code; char name[128]; };
__global__ void k_describe_func(const FuncJob* d_jobs, const TuEnv* d_envs, const char* d_src, const uint32_t* d_tok_off, uint32_t jid, FailedFunc* d_out) {
    const FuncJob& fj = d_jobs[jid];
    const TuEnv& env = d_envs[fj.tu_id];
    const SymRec& s = env.syms[fj.sym_id];
    const char* nm = tu_str_ptr(env, d_src, s.name_off);
    uint32_t n = (s.name_len < 127u) ? s.name_len : 127u;
    for (uint32_t i = 0; i < n; i++) d_out->name[i] = nm[i];
    d_out->name[n] = 0;
    d_out->tu_id = fj.tu_id; d_out->tokens = fj.tok_len; d_out->error_code = fj.error_code;
    d_out->src_off = d_tok_off[fj.code_off > fj.body_start && fj.code_off <= fj.body_end ? fj.code_off : fj.body_start];
}

// The rest of the sentence "could not compile ...: ".
static const char* error_text(int32_t code) {
    switch (code) {
        case ERR_NESTING:     return "it is nested too deeply";
        case -98: case ERR_TABLES: return "it is too large";
        case -99:             return "out of compiler memory";
        case ERR_UNION_CAST:  return "it casts a value to a union that has no member of its type";
        case ERR_NO_LABEL:    return "it jumps to a label that does not exist";
        case ERR_INIT:        return "an initializer does not fit the type of its object";
        case ERR_NO_MEMBER:   return "it names a struct member that does not exist";
        case ERR_UNDECLARED:  return "it uses a name that is not declared";
        case ERR_OPERANDS:    return "the types of an operator, conversion or argument do not fit";
        case ERR_COMPLEX:     return "arithmetic with _Complex is not supported";
        case ERR_NESTED_FUNC: return "functions inside functions are not supported";
        case ERR_ALLOCA: return "it calls alloca in the arguments of another call";
        case ERR_VLA: return "an array of variable length can't be static or extern";
        case ERR_BUILTIN:     return "it uses a compiler builtin that is not supported";
        case ERR_ASM_OPERAND: return "it has an inline asm operand that is not supported";
        case ERR_VECTOR:      return "it uses a vector operation or type that is not supported";
        case ERR_CLEANUP:     return "a cleanup function is not declared";
        case ERR_EXPRESSION:  return "an expression is missing or not supported";
        case ERR_DECL_ATTR:   return "an attribute is not supported there";
        case ERR_INCOMPLETE:  return "it needs the size of a type that is not complete";
        case ERR_ARG_COUNT:   return "a call has the wrong number of arguments";
        case ERR_LVALUE:      return "it needs an object to assign to or to take the address of";
        case ERR_ASSERT:      return "a static assertion is false";
        case ERR_ARRAY_SIZE:  return "the size of an array is negative or too large";
        case ERR_SYNTAX:      return "a `;`, `)` or `]` is missing";
        case ERR_TYPE_NAME:   return "its type is not declared";
        case ERR_REDECLARED:  return "it declares a name twice in one block, or has two defaults in a switch";
        case ERR_STRAY_CASE:  return "a case is not in a switch";
        default:              return "no code was generated";
    }
}
// A file-scope declaration that can't be compiled, or an initializer that is not constant or does not fit.
static bool report_bad_init(const std::vector<TuEnv>& envs, const char* d_src, const char* d_pch_src, CompiledObjResult& out) {
    for (uint32_t tu = 0; tu < envs.size(); tu++) {
        const TuEnv& e = envs[tu];
        if (e.init_error_len == 0u) continue;
        const char* src = (e.init_error_off & 0x40000000u) ? d_pch_src : d_src;
        char text[64] = {};
        const uint32_t n = e.init_error_len < sizeof(text) - 1 ? e.init_error_len : (uint32_t)sizeof(text) - 1;
        HIP_CHECK(hipMemcpy(text, src + (e.init_error_off & 0x3FFFFFFFu), n, hipMemcpyDeviceToHost));
        out.error = e.init_error_code != 0 ? std::string("the declaration at '") + text + "': " + error_text(e.init_error_code)
                                           : std::string("the initializer at '") + text + "' is not constant or does not fit the type of its object";
        out.error_tu = tu;
        if (!(e.init_error_off & 0x40000000u)) out.error_off = e.init_error_off;
        return true;
    }
    return false;
}

// HIP_CC_POISON=1: fills the scratch memory of the function workers with garbage. New VRAM is mostly
// zero, so a field that is used without being set only goes wrong after the pool was used before.
__global__ void k_poison(uint32_t* d_mem, size_t words) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x) d_mem[i] = 0x5B5B5B5Bu;
}

// Lists the functions that need larger tables (bit 0 of d_ctrl[1]) or a larger stack (bit 1).
__global__ void k_find_outgrown(const FuncJob* d_jobs, uint32_t num_jobs, uint32_t* d_list, uint32_t cap, uint32_t* d_ctrl) {
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < num_jobs; j += gridDim.x * blockDim.x) {
        const int32_t code = d_jobs[j].error_code;
        const uint32_t need = (code == ERR_TABLES || code == -98) ? 1u : (code == ERR_NESTING) ? 2u : 0u;
        if (need == 0u) continue;
        atomicOr(&d_ctrl[1], need);
        const uint32_t i = atomicAdd(&d_ctrl[0], 1u);
        if (i < cap) d_list[i] = j;
    }
}
// Before a function is compiled again: the statics that it has put into custom sections are there from the first time.
// Programs go through such sections as a list, so they become ordinary variables, which are removed because nothing uses them.
__global__ void k_forget_entries(const FuncJob* d_jobs, const uint32_t* d_list, uint32_t n, TuEnv* d_envs) {
    if (blockIdx.x >= n) return;
    const FuncJob& fj = d_jobs[d_list[blockIdx.x]];
    TuEnv& env = d_envs[fj.tu_id];
    char own[16] = {'.', 'L', 's'}; // see "unique synthetic name" in the function parser
    uint32_t len = 3u, unit = 1u;
    while (fj.sym_id / unit >= 10u) unit *= 10u;
    for (; unit; unit /= 10u) own[len++] = (char)('0' + fj.sym_id / unit % 10u);
    own[len++] = '_';
    const uint32_t items = std::min(env.num_cdata_items, env.max_cdata_items), syms = std::min(env.num_syms, env.max_syms), relocs = std::min(env.num_data_relocs, env.max_data_relocs);
    for (uint32_t i = threadIdx.x; i < items; i += blockDim.x) {
        CustomDataItem& it = env.cdata_items[i];
        if (it.sym_id >= syms || !(env.syms[it.sym_id].name_off & 0x80000000u)) continue;
        SymRec& s = env.syms[it.sym_id];
        const char* name = env.synth_names + (s.name_off & 0x7FFFFFFFu);
        bool mine = s.name_len > len;
        for (uint32_t c = 0; c < len && mine; c++) mine = name[c] == own[c];
        if (!mine) continue;
        const bool data = it.data_off != UINT32_MAX;
        for (uint32_t k = 0; k < relocs && data; k++) {
            RelocRec& r = env.data_relocs[k];
            if (r.src_sec >= SEC_FIRST_CUSTOM && r.offset >= it.data_off && r.offset < it.data_off + it.size) r.src_sec = SEC_DATA;
        }
        s.section = data ? SEC_DATA : SEC_BSS;
        s.marks = 0;
        it.sec_idx = 0xFFu; // no section
    }
}
// `again`: before the functions run again that didn't have enough
__global__ void k_set_stack_bytes(TuEnv* d_envs, uint32_t num_tus, uint32_t bytes, bool again) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num_tus; i += gridDim.x * blockDim.x) {
        d_envs[i].stack_bytes = bytes;
        TuEnv& e = d_envs[i];
        // What is left in `deep` was not in one of these functions: the whole batch has to run again.
        if (again && !(e.deep[0] | e.deep[1] | e.deep[2] | e.deep[3])) e.overflow &= ~(1u << TBL_STACK);
    }
}

// Compiles the batch once; returns the full tables as a TuTable bit mask, in
// which case `out` holds no objects.
static uint32_t run_backend_once(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags,
    const GpuPchContext* pch,
    const int8_t* d_tu_pch_id,
    TableScale& scale, bool first)
{
    BackendPool& P = g_backend_pool;
    P.init_events();

    bool use_pch = (pch && pch->num_pchs > 0 && d_tu_pch_id != nullptr);
    TokenStreamSoA pch_ts{};
    if (use_pch) pch_ts = pch->pch_ts;

    const uint32_t avg_tok = (uint32_t)(ts.file_tokens / (num_tus ? num_tus : 1)); // as if each file had its own
    bool heavy_tu = (avg_tok > 120000) || (use_pch && pch->max_pch_syms > 6000) || (num_tus <= 8 && ts.file_tokens > 200000);
    bool single_giant = (num_tus <= 8 && ts.file_tokens > 200000);
    static ScaleMemory sizes;
    const uint32_t kind = compile_flags * 8u + (heavy_tu ? 1u : 0u) + (single_giant ? 2u : 0u) + (heavy_tu && num_tus >= 32u ? 4u : 0u);
    if (first) scale = sizes.start(kind, num_tus);
    // In a large batch, the tables of all files together decide how many files fit into memory. In Linux, the largest file has
    // 26,000 types, 23,000 fields, 30,000 parameters, 36,000 symbols and about 15,000 functions. One that needs more is set aside.
    const bool many_heavy = heavy_tu && num_tus >= 32u;
    const uint32_t MAX_TYPES_TU   = scale.mul[TBL_TYPES] * (single_giant ? 65536 : (many_heavy ? 32768 : (heavy_tu ? 49152 : 8192)));
    const uint32_t MAX_FIELDS_TU  = scale.mul[TBL_FIELDS] * (single_giant ? 131072 : (many_heavy ? 32768 : (heavy_tu ? 98304 : 16384)));
    const uint32_t MAX_PARAMS_TU  = scale.mul[TBL_PARAMS] * (single_giant ? 131072 : (many_heavy ? 40960 : (heavy_tu ? 98304 : 16384)));
    const uint32_t MAX_SYMS_TU    = scale.mul[TBL_SYMS] * (single_giant ? 65536 : (many_heavy ? 40960 : (heavy_tu ? 49152 : 8192)));
    const uint32_t MAX_RODATA_TU  = scale.mul[TBL_RODATA] * (single_giant ? (8 * 1024 * 1024) : (many_heavy ? (192 * 1024) : (256 * 1024)));
    const uint32_t MAX_DATA_TU    = scale.mul[TBL_DATA] * (single_giant ? (8 * 1024 * 1024) : (many_heavy ? (384 * 1024) : (640 * 1024)));
    const uint32_t MAX_DRELOC_TU  = scale.mul[TBL_DRELOCS] * (single_giant ? 65536 : (heavy_tu ? 16384 : 4096));
    const uint32_t MAX_SYNTH_TU   = scale.mul[TBL_SYNTH] * (single_giant ? (1024 * 1024) : (64 * 1024));
    const uint32_t MAX_ASM_TXT_TU = scale.mul[TBL_ASM] * ((compile_flags & CF_KERNEL_MODEL) ? (512 * 1024) : (16 * 1024));
    const uint32_t MAX_JOBS_TU    = scale.mul[TBL_JOBS] * (many_heavy ? 20480 : (heavy_tu ? 28672 : 4096));

    TypeRec*      d_all_types   = P.types.ensure<TypeRec>((size_t)num_tus * MAX_TYPES_TU);
    FieldRec*     d_all_fields  = P.fields.ensure<FieldRec>((size_t)num_tus * MAX_FIELDS_TU);
    FuncParamRec* d_all_params  = P.params.ensure<FuncParamRec>((size_t)num_tus * MAX_PARAMS_TU);
    SymRec*       d_all_syms    = P.syms.ensure<SymRec>((size_t)num_tus * MAX_SYMS_TU);
    int32_t*      d_all_shash   = P.shash.ensure<int32_t>((size_t)num_tus * TU_SYM_HASH_CAP);
    int32_t*      d_all_thash   = P.thash.ensure<int32_t>((size_t)num_tus * TU_SYM_HASH_CAP);
    uint8_t*      d_all_rodata  = P.rodata.ensure<uint8_t>((size_t)num_tus * MAX_RODATA_TU);
    uint8_t*      d_all_data    = P.data.ensure<uint8_t>((size_t)num_tus * MAX_DATA_TU);
    RelocRec*     d_all_drelocs = P.drelocs.ensure<RelocRec>((size_t)num_tus * MAX_DRELOC_TU);
    char*         d_all_synth   = P.synth.ensure<char>((size_t)num_tus * MAX_SYNTH_TU);
    CustomSecRec* d_all_csecs   = P.csecs.ensure<CustomSecRec>((size_t)num_tus * MAX_CUSTOM_SECS_TU);
    const uint32_t cdata_cap = MAX_CDATA_ITEMS_TU * scale.mul[TBL_SYMS];
    CustomDataItem* d_all_cdata = P.cdata.ensure<CustomDataItem>((size_t)num_tus * cdata_cap);
    char*         d_all_asm_txt = P.asm_text.ensure<char>((size_t)num_tus * MAX_ASM_TXT_TU);
    TuEnv*        d_envs        = P.envs.ensure<TuEnv>(num_tus);

    auto be_t0 = std::chrono::high_resolution_clock::now();
    // When use_pch is true, k_clone_pch_envs fills shash/thash AND zeroes ONLY unused tails [ns..max_syms) & [dsz..data_cap)!
    // Eliminates 1.91 GB of redundant synchronous hipMemset per wave on Linux!
    if (!use_pch) {
        HIP_CHECK(hipMemsetAsync(d_all_shash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
        HIP_CHECK(hipMemsetAsync(d_all_thash, 0xFF, (size_t)num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
        HIP_CHECK(hipMemsetAsync(d_all_data,  0x00, (size_t)num_tus * MAX_DATA_TU));
        HIP_CHECK(hipMemsetAsync(d_all_syms,  0x00, (size_t)num_tus * MAX_SYMS_TU * sizeof(SymRec)));
    }

    std::vector<TuEnv> h_envs(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        TuEnv& e = h_envs[t];
        memset(&e, 0, sizeof(e));
        e.types           = d_all_types   + (size_t)t * MAX_TYPES_TU;   e.max_types       = MAX_TYPES_TU;
        e.fields          = d_all_fields  + (size_t)t * MAX_FIELDS_TU;  e.max_fields      = MAX_FIELDS_TU;
        e.params          = d_all_params  + (size_t)t * MAX_PARAMS_TU;  e.max_params      = MAX_PARAMS_TU;
        e.syms            = d_all_syms    + (size_t)t * MAX_SYMS_TU;    e.max_syms        = MAX_SYMS_TU;
        e.sym_hash        = d_all_shash   + (size_t)t * TU_SYM_HASH_CAP;
        e.tag_hash        = d_all_thash   + (size_t)t * TU_SYM_HASH_CAP;
        e.rodata          = d_all_rodata  + (size_t)t * MAX_RODATA_TU;  e.rodata_cap      = MAX_RODATA_TU;
        e.data            = d_all_data    + (size_t)t * MAX_DATA_TU;    e.data_cap        = MAX_DATA_TU;
        e.data_relocs     = d_all_drelocs + (size_t)t * MAX_DRELOC_TU;  e.max_data_relocs = MAX_DRELOC_TU;
        e.synth_names     = d_all_synth   + (size_t)t * MAX_SYNTH_TU;   e.synth_cap       = MAX_SYNTH_TU;
        e.single_threaded = 1u;
        e.compile_flags   = compile_flags;
        e.custom_secs     = d_all_csecs   + (size_t)t * MAX_CUSTOM_SECS_TU; e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items     = d_all_cdata   + (size_t)t * cdata_cap; e.max_cdata_items = cdata_cap;
        e.asm_text        = d_all_asm_txt + (size_t)t * MAX_ASM_TXT_TU;     e.asm_text_cap    = MAX_ASM_TXT_TU;
        e.wave_src        = ts.d_src;
        e.text            = ts.shared;
        e.text_base       = ts.shared.d_base + (size_t)t * ts.shared.n_segs;
        e.pch_src         = pch_ts.d_src;
        e.stack_bytes     = GPU_STACK_BYTES * scale.mul[TBL_STACK];
    }
    HIP_CHECK(hipMemcpy(d_envs, h_envs.data(), sizeof(TuEnv) * num_tus, hipMemcpyHostToDevice));

    float fms = 0;
    FuncJob*     d_raw_jobs       = P.raw_jobs.ensure<FuncJob>((size_t)num_tus * MAX_JOBS_TU);
    uint32_t*    d_fcnt           = P.fcnt.ensure<uint32_t>(num_tus + 1);
    uint32_t*    d_foff           = P.foff.ensure<uint32_t>(num_tus + 1);
    const uint32_t sm_cnt         = (uint32_t)gpu_dev_info().sm_count;
    uint32_t     max_decl_w       = sm_cnt * 7u;
    uint32_t     decl_workers     = (num_tus < max_decl_w) ? num_tus : max_decl_w;
    if (decl_workers < 1) decl_workers = 1;
    uint32_t     struct_workers   = sm_cnt * 16u; // 16 blocks/SM on all cores
    uint32_t     scr_cnt          = (decl_workers > struct_workers) ? decl_workers : struct_workers;
    DeclScratch* d_decl_scratches = P.decl_scratches.ensure<DeclScratch>(scr_cnt);
    const FileItems files = find_declarations(P, ts, num_tus);
    uint32_t     max_deferred     = files.kinds[0] + num_tus * 512u + 8192u; // and what isn't as plain
    max_deferred *= scale.mul[TBL_DECLS];
    DeferredFuncDecl* d_deferred  = P.deferred_decls.ensure<DeferredFuncDecl>(max_deferred);
    uint32_t     max_def_structs  = files.kinds[1] + num_tus * 256u + 4096u;
    DeferredStructDef* d_def_structs = P.deferred_structs.ensure<DeferredStructDef>(max_def_structs);
    uint32_t     max_def_inits    = files.kinds[2] + num_tus * 1024u + 16384u;
    DeferredGlobalInit* d_def_inits = P.deferred_inits.ensure<DeferredGlobalInit>(max_def_inits);
    uint32_t*    d_bumps          = P.bumps.ensure<uint32_t>(48); // [8..23]=counters, [24..31]=3A trace, [32..39]=3Bi trace
    uint32_t*    d_slow_structs   = P.slow_structs.ensure<uint32_t>(max_def_structs);
    HIP_CHECK(hipMemsetAsync(d_fcnt, 0, (num_tus + 1) * sizeof(uint32_t)));
    HIP_CHECK(hipMemsetAsync(d_bumps + 8, 0, sizeof(uint32_t) * 32));

    // The files with the most tokens first
    uint32_t* d_tu_order = nullptr;
    if (num_tus > 1) {
        uint32_t* d_tk_in  = P.keys_in.ensure<uint32_t>(num_tus);
        uint32_t* d_tk_out = P.keys_out.ensure<uint32_t>(num_tus);
        uint32_t* d_tv_in  = P.vals_in.ensure<uint32_t>(num_tus);
        uint32_t* d_tv_out = P.vals_out.ensure<uint32_t>(num_tus);
        k_extract_tu_toks<<<(num_tus + 63) / 64, 64>>>(d_tus, num_tus, d_tk_in, d_tv_in);
        size_t tb_ds = 0;
        HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(nullptr, tb_ds, d_tk_in, d_tk_out, d_tv_in, d_tv_out, num_tus));
        void* dt = P.prim_tmp.ensure<uint8_t>(tb_ds + 16);
        HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(dt, tb_ds, d_tk_in, d_tk_out, d_tv_in, d_tv_out, num_tus));
        d_tu_order = d_tv_out;
    }

    bool tr = (getenv("HIP_CC_TRACE") != nullptr);
    // Start background pinned-host alloc NOW (all PCH + Frontend + BackendPool hipMallocs are DONE -> zero lock contention!)
    if (out.start_bg_pin) { out.start_bg_pin(); out.start_bg_pin = nullptr; }
    // Phase 3: Optional Multi-PCH Clone (~2ms) + LPT Work-Stealing Decl Pass (non-atomic/non-volatile!)
    if (tr) {
        double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - be_t0).count();
        fprintf(stderr, "[TRACE] Decl start (setup=%.2fms)\n", setup_ms); fflush(stderr);
    }
    HIP_CHECK(hipEventRecord(P.ev0));
    hipEvent_t de_cl = nullptr, de_pre = nullptr, de_3a = nullptr, de_3sf = nullptr, de_3ss = nullptr, de_3s = nullptr, de_3f = nullptr, de_3i = nullptr;
    if (tr) {
        HIP_CHECK(hipEventCreate(&de_cl)); HIP_CHECK(hipEventCreate(&de_pre));
        HIP_CHECK(hipEventCreate(&de_3a));
        HIP_CHECK(hipEventCreate(&de_3sf)); HIP_CHECK(hipEventCreate(&de_3ss));
        HIP_CHECK(hipEventCreate(&de_3s)); HIP_CHECK(hipEventCreate(&de_3f));
        HIP_CHECK(hipEventCreate(&de_3i));
    }
    if (use_pch) {
        k_clone_pch_envs<<<num_tus, 256>>>(
            (const TuEnv*)pch->d_pch_envs, (const FuncJob*)pch->d_pch_raw_jobs,
            pch->d_pch_fcnt, pch->pch_max_jobs, d_tu_pch_id,
            d_envs, d_raw_jobs, MAX_JOBS_TU, d_fcnt, num_tus);
    }
    if (tr) HIP_CHECK(hipEventRecord(de_cl));
    // Known this early, a table that is too small costs next to nothing. In a large batch, the file is set aside later.
    if (num_tus <= 8u && files.asm_room > MAX_ASM_TXT_TU) {
        scale.need[TBL_ASM] = (float)(files.asm_room + files.asm_room / 8u) / (float)MAX_ASM_TXT_TU;
        return 1u << TBL_ASM;
    }
    if (tr) HIP_CHECK(hipEventRecord(de_pre));
    TokenStreamSoA decl_ts = ts;
    decl_ts.strings = P.long_strings.ensure<LongStrings>(1u);
    HIP_CHECK(hipMemsetAsync(&decl_ts.strings->n, 0, sizeof(uint32_t)));
    if (!getenv("HIP_CC_IN_ORDER")) { // to compare the two ways
        AoRun r{};
        r.ts = ts; r.n_files = num_tus; r.envs = d_envs;
        r.jobs = d_raw_jobs; r.max_jobs = MAX_JOBS_TU; r.num_jobs = d_fcnt;
        r.funcs = d_deferred; r.num_funcs = d_bumps + 9; r.max_funcs = max_deferred;
        r.structs = d_def_structs; r.num_structs = d_bumps + 10; r.max_structs = max_def_structs;
        uint32_t items = 0u, left = 0u, rounds = 0u;
        const auto t0 = std::chrono::high_resolution_clock::now();
        r.inits = d_def_inits; r.num_inits = d_bumps + 17; r.max_inits = max_def_inits;
        declare_in_any_order(P, r, files, sm_cnt * 6u, items, rounds);
        if (tr && items) {
            std::vector<uint32_t> n(files.n_windows), base(files.n_windows), file_of(files.n_windows), per_file(num_tus);
            HIP_CHECK(hipMemcpy(n.data(), files.cnts, sizeof(uint32_t) * n.size(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(base.data(), files.base, sizeof(uint32_t) * n.size(), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(file_of.data(), files.file_of, sizeof(uint32_t) * n.size(), hipMemcpyDeviceToHost));
            left = 0u; uint32_t most = 0u;
            for (uint32_t c = 0; c < n.size(); c++) { left += n[c]; most = std::max(most, per_file[file_of[c]] += n[c]); }
            if (const char* e = getenv("HIP_CC_LEFT")) { // what is left, for HIP_CC_LEFT examples of each kind
                std::map<std::string, std::pair<uint32_t, std::vector<std::string>>> kinds;
                std::vector<PreDeclItem> part(PRE_WINDOW);
                for (uint32_t c = 0; c < n.size(); c++) if (n[c]) {
                    HIP_CHECK(hipMemcpy(part.data(), files.items + base[c], sizeof(PreDeclItem) * n[c], hipMemcpyDeviceToHost));
                    for (uint32_t i = 0; i < n[c]; i++) {
                        const PreDeclItem& it = part[i];
                        uint32_t at[2] = {}, end = 0;
                        HIP_CHECK(hipMemcpy(&at[0], ts.d_off + it.start_pos, 4, hipMemcpyDeviceToHost)); HIP_CHECK(hipMemcpy(&end, ts.d_off + std::max(it.end_pos, it.start_pos), 4, hipMemcpyDeviceToHost));
                        std::string text(std::min<uint32_t>(end > at[0] ? end - at[0] + 1u : 1u, 150u), ' ');
                        HIP_CHECK(hipMemcpy(&text[0], ts.d_src + at[0], text.size(), hipMemcpyDeviceToHost));
                        for (char& ch : text) if (ch == '\n') ch = ' ';
                        auto& k = kinds[std::to_string(it.meta >> 24) + "/" + std::to_string(it.meta >> 16 & 0xFF)];
                        k.first++; if (k.second.size() < (size_t)atoi(e)) k.second.push_back(text);
                    }
                }
                for (auto& k : kinds) { fprintf(stderr, "[LEFT] kind %s: %u\n", k.first.c_str(), k.second.first); for (auto& t : k.second.second) fprintf(stderr, "    %s\n", t.c_str()); }
            }
            fprintf(stderr, "[TRACE] in any order: %u of %u declarations in %u rounds, %.2f ms; at most %u are left of one file\n", items - left, items, rounds, std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count(), most);
        }
    }
    k_decl_pass<<<decl_workers, 32>>>(
        decl_ts, d_tus, d_tu_order, num_tus, d_bumps + 8, d_envs, d_raw_jobs, MAX_JOBS_TU,
        d_fcnt, d_decl_scratches, d_deferred, d_bumps + 9, max_deferred,
        d_def_structs, d_bumps + 10, max_def_structs,
        tr ? (d_bumps + 24) : nullptr,
        d_def_inits, d_bumps + 17, max_def_inits,
        files);
    if (files.asm_room) k_top_asm_copy<<<files.n_windows, 256>>>(ts, files, d_envs);
    if (tr) HIP_CHECK(hipEventRecord(de_3a));
    // Phase 3B-Struct Part 1A (FAST): 32-thread SMEM 12-field zero-divergence parser (256 thr/SM on all cores)
    k_decl_deferred_structs_fast<<<sm_cnt * 8u, 32>>>(
        ts, d_def_structs, d_bumps + 10, max_def_structs, d_envs, d_slow_structs, d_bumps + 19);
    // Read [9]=n_def, [10]=n_def_structs, [17]=n_def_inits, [19]=n_slow_str in ONE tiny D2H!
    uint32_t h_3a_cnts[12] = {};
    HIP_CHECK(hipMemcpy(h_3a_cnts, d_bumps + 9, sizeof(uint32_t) * 12, hipMemcpyDeviceToHost));
    if (h_3a_cnts[0] > max_deferred) return 1u << TBL_DECLS;
    uint32_t h_n_def_pre    = (h_3a_cnts[0]  < max_deferred)    ? h_3a_cnts[0]  : max_deferred;
    uint32_t h_n_str_pre    = (h_3a_cnts[1]  < max_def_structs) ? h_3a_cnts[1]  : max_def_structs;
    uint32_t h_ni_pre       = (h_3a_cnts[8]  < max_def_inits)   ? h_3a_cnts[8]  : max_def_inits;
    uint32_t h_n_slow_str   = (h_3a_cnts[10] < max_def_structs) ? h_3a_cnts[10] : max_def_structs;
    if (tr) HIP_CHECK(hipEventRecord(de_3sf));
    if (h_n_slow_str > 0u) {
        uint32_t sw = (h_n_slow_str < struct_workers) ? h_n_slow_str : struct_workers;
        k_decl_deferred_structs_slow<<<sw, 1>>>(
            ts, d_def_structs, d_slow_structs, h_n_slow_str, d_bumps + 10, max_def_structs,
            d_bumps + 16, d_envs, d_decl_scratches);
    }
    if (tr) HIP_CHECK(hipEventRecord(de_3ss));
    // Phase 3B-Struct Part 2: iterative SysV AMD64 layout
    uint32_t layout_passes = 0u, layout_p0_rem = 0u;
    if (h_n_str_pre > 0u) {
        uint32_t lg0 = (h_n_str_pre + 127u) / 128u;
        if (lg0 > sm_cnt * 4u) lg0 = sm_cnt * 4u;
        layout_all_deferred_structs(P, ts, d_def_structs, d_bumps + 10, max_def_structs, d_envs, d_decl_scratches, scr_cnt,
                                    d_bumps + 20, lg0, sm_cnt, layout_passes, layout_p0_rem);
    }
    k_ao_size_arrays<<<num_tus * 8u, 64>>>(num_tus, d_envs);
    if (tr) HIP_CHECK(hipEventRecord(de_3s));
    // Phase 3B-Func is now LAZY (runs AFTER BFS on ONLY ~4% live/called functions!)
    if (tr) HIP_CHECK(hipEventRecord(de_3f));
    if (h_ni_pre > 0u) {
        place_noted_vars(P, ts, d_def_inits, h_ni_pre, d_envs, num_tus);
        // Multi-warp expansion for giant 2D int-expr arrays (`crc32table_be`) & 1D braced arrays (`avcodec_options`)!
        k_expand_big_inits<<<(h_ni_pre + 63u) / 64u, 64>>>(
            ts, d_def_inits, h_ni_pre, d_bumps + 17, max_def_inits, d_envs);
        HIP_CHECK(hipMemcpy(&h_ni_pre, d_bumps + 17, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (h_ni_pre > max_def_inits) h_ni_pre = max_def_inits;
        uint32_t* d_init_order = nullptr;
        if (h_ni_pre > 32u) {
            uint32_t* d_ik_in  = P.keys_in.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_ik_out = P.keys_out.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_iv_in  = P.vals_in.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_iv_out = P.vals_out.ensure<uint32_t>(h_ni_pre);
            k_extract_init_lens<<<(h_ni_pre + 63u) / 64u, 64>>>(d_def_inits, h_ni_pre, d_ik_in, d_iv_in);
            size_t tb_is = 0;
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(nullptr, tb_is, d_ik_in, d_ik_out, d_iv_in, d_iv_out, h_ni_pre));
            void* dt_i = P.prim_tmp.ensure<uint8_t>(tb_is + 16);
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(dt_i, tb_is, d_ik_in, d_ik_out, d_iv_in, d_iv_out, h_ni_pre));
            d_init_order = d_iv_out;
        }
        uint32_t init_w = (h_ni_pre < sm_cnt * 6u) ? h_ni_pre : (sm_cnt * 6u);
        k_decl_deferred_inits<<<init_w, 32>>>(
            decl_ts, d_def_inits, d_init_order, d_bumps + 17, max_def_inits, d_bumps + 18, d_envs,
            d_deferred, tr ? (d_bumps + 32) : nullptr);
    }
    uint32_t long_strings = 0u;
    HIP_CHECK(hipMemcpy(&long_strings, &decl_ts.strings->n, sizeof(uint32_t), hipMemcpyDeviceToHost));
    long_strings = std::min(long_strings, (uint32_t)LongStrings::MAX);
    if (long_strings) k_long_strings<<<long_strings, 256>>>(decl_ts, long_strings);
    if (tr) HIP_CHECK(hipEventRecord(de_3i));
    if (out.may_set_aside) {
        HIP_CHECK(hipMemcpy(h_envs.data(), d_envs, sizeof(TuEnv) * num_tus, hipMemcpyDeviceToHost));
        std::vector<uint32_t> aside;
        for (uint32_t t = 0; t < num_tus; t++) if (tu_full_tables(h_envs[t])) aside.push_back(t);
        if (aside.size() <= 4u && aside.size() * 8u <= num_tus) { // alone, a file takes about a fourth of the time of a second pass
            for (uint32_t t : aside) {
                TuEnv& e = h_envs[t];
                if (tr) for (uint32_t k = 0, full = tu_full_tables(e); k < TBL_COUNT; k++) if (full & (1u << k)) fprintf(stderr, "[TRACE] file %u is set aside: its table of %s was full\n", t, TU_TABLE_NAMES[k]);
                e.num_types = std::min(e.num_types, e.max_types); e.num_fields = std::min(e.num_fields, e.max_fields); e.num_params = std::min(e.num_params, e.max_params);
                e.num_syms = e.rodata_size = e.data_size = e.bss_size = e.num_data_relocs = e.synth_used = e.num_custom_secs = e.num_cdata_items = 0u;
                e.asm_text_used = e.num_top_asms = e.has_real_asm = e.init_error_len = e.overflow = 0u;
                e.init_error_code = 0;
                HIP_CHECK(hipMemcpy(d_envs + t, &e, sizeof(e), hipMemcpyHostToDevice));
                HIP_CHECK(hipMemsetAsync(d_fcnt + t, 0, sizeof(uint32_t))); // no functions
            }
            out.set_aside = std::move(aside);
        }
    }
    size_t tb = 0;
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb, d_fcnt, d_foff, num_tus + 1));
    void* d_tmp = P.prim_tmp.ensure<uint8_t>(tb + 16);
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb, d_fcnt, d_foff, num_tus + 1));
    uint32_t total_funcs = 0;
    HIP_CHECK(hipMemcpy(&total_funcs, d_foff + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_decl_pass_ms = fms;
    prof.total_funcs = total_funcs;
    if (tr) {
        uint32_t dt[6] = {};
        HIP_CHECK(hipMemcpy(dt, d_bumps + 24, sizeof(uint32_t) * 6, hipMemcpyDeviceToHost));
        uint32_t it[7] = {};
        if (h_ni_pre > 0u) HIP_CHECK(hipMemcpy(it, d_bumps + 32, sizeof(uint32_t) * 7, hipMemcpyDeviceToHost));
        float mcl = 0, mpre = 0, m3a = 0, m3sf = 0, m3ss = 0, m3sl = 0, m3s = 0, m3f = 0, m3i = 0;
        HIP_CHECK(hipEventElapsedTime(&mcl, P.ev0, de_cl));
        HIP_CHECK(hipEventElapsedTime(&mpre, de_cl, de_pre));
        HIP_CHECK(hipEventElapsedTime(&m3a, de_pre, de_3a));
        HIP_CHECK(hipEventElapsedTime(&m3sf, de_3a, de_3sf));
        HIP_CHECK(hipEventElapsedTime(&m3ss, de_3sf, de_3ss));
        HIP_CHECK(hipEventElapsedTime(&m3sl, de_3ss, de_3s));
        HIP_CHECK(hipEventElapsedTime(&m3s, de_3a, de_3s));
        HIP_CHECK(hipEventElapsedTime(&m3f, de_3s, de_3f));
        HIP_CHECK(hipEventElapsedTime(&m3i, de_3f, de_3i));
        fprintf(stderr, "[TRACE] Decl done (%.2fms [cl=%.2f pre=%.2f 3A=%.2f 3Bs=%.2f(n=%u f=%.2f s=%.2f(%u) lay=%.2f(p=%u,r0=%u)) 3Bf=LAZY(raw=%u) 3Bi=%.2f(n=%u)] funcs=%u slow_decl=%uKclk@tu=%u(%u toks,scan=%uK,brk=%u,d=%u))\n",
                fms, mcl, mpre, m3a, m3s, h_n_str_pre, m3sf, m3ss, h_n_slow_str, m3sl, layout_passes, layout_p0_rem, h_n_def_pre, m3i, h_ni_pre, total_funcs, dt[0], dt[1], dt[2], dt[3], dt[4], dt[5]);
        if (h_ni_pre > 0u && it[0] > 0u) {
            char iname[96] = "-";
            if (it[1] < num_tus && it[2] < MAX_SYMS_TU) {
                SymRec sr{};
                HIP_CHECK(hipMemcpy(&sr, h_envs[it[1]].syms + it[2], sizeof(SymRec), hipMemcpyDeviceToHost));
                uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
                if (nl > 0 && !(sr.name_off & 0xC0000000u)) {
                    HIP_CHECK(hipMemcpy(iname, ts.d_src + sr.name_off, nl, hipMemcpyDeviceToHost)); iname[nl] = 0;
                } else if (nl > 0 && (sr.name_off & 0x40000000u) && pch_ts.d_src) {
                    HIP_CHECK(hipMemcpy(iname, pch_ts.d_src + (sr.name_off & 0x3FFFFFFFu), nl, hipMemcpyDeviceToHost)); iname[nl] = 0;
                }
            }
            fprintf(stderr, "[TRACE-3BI] slow=%uKclk@tu=%u sym=%s ntoks=%u vt=%u et=%u mode=%u fb=%u tot_fb=%u\n",
                    it[0], it[1], iname, it[3], it[4] >> 8, it[4] & 0xFFu, it[5] >> 8, it[5] & 0xFFu, it[6]);
        }
        fflush(stderr);
        hipEventDestroy(de_cl); hipEventDestroy(de_pre); hipEventDestroy(de_3a); hipEventDestroy(de_3sf); hipEventDestroy(de_3ss);
        hipEventDestroy(de_3s); hipEventDestroy(de_3f); hipEventDestroy(de_3i);
    }

    uint32_t raw_total = total_funcs;
    uint32_t raw_alloc = raw_total ? raw_total : 1;
    FuncJob*  d_flat_raw = P.raw_flat_jobs.ensure<FuncJob>(raw_alloc);
    uint32_t* d_keys_in  = P.keys_in.ensure<uint32_t>(raw_alloc);
    uint32_t* d_keys_out = P.keys_out.ensure<uint32_t>(raw_alloc);
    uint32_t* d_vals_in  = P.vals_in.ensure<uint32_t>(raw_alloc);
    uint32_t* d_vals_out = P.vals_out.ensure<uint32_t>(raw_alloc);
    uint32_t* d_sym_map  = P.sym_map.ensure<uint32_t>((size_t)num_tus * MAX_SYMS_TU);

    hipEvent_t se_0, se_1, se_2, se_2f, se_3, se_4, se_5, se_6, se_c1, se_c2;
    if (tr) {
        hipEventCreate(&se_0); hipEventCreate(&se_1); hipEventCreate(&se_2); hipEventCreate(&se_2f);
        hipEventCreate(&se_3); hipEventCreate(&se_4); hipEventCreate(&se_5);
        hipEventCreate(&se_6); hipEventCreate(&se_c1); hipEventCreate(&se_c2);
    }
    int bfs_iters = 0;
    uint32_t bfs_alive = 0;
    uint32_t n_live_def = 0;
    uint32_t n_const_cands = 0;
    uint32_t n_const_found = 0;

    HIP_CHECK(hipEventRecord(P.ev0));
    if (tr) HIP_CHECK(hipEventRecord(se_0));

    // GPU-Parallel Dead `static inline` BFS Reachability Pass + Lazy Phase 3B-Func!
    FuncJob* d_jobs = d_flat_raw;
    uint32_t* d_bfs_queue = nullptr;
    if (raw_total > 0) {
        uint32_t* d_job_alive   = P.job_alive.ensure<uint32_t>(raw_alloc);
        d_bfs_queue             = P.front_a.ensure<uint32_t>(raw_alloc);
        uint32_t* d_const_cands = P.front_b.ensure<uint32_t>(raw_alloc);
        uint32_t* d_live_cnt    = P.live_cnt.ensure<uint32_t>(num_tus + 1);
        uint32_t* d_live_off    = P.live_off.ensure<uint32_t>(num_tus + 1);
        uint32_t* d_def_claimed = nullptr;
        uint32_t* d_live_def_idx = nullptr;
        if (h_n_def_pre > 0u) {
            uint32_t claim_words = (h_n_def_pre + 31u) >> 5;
            d_def_claimed  = P.def_claimed.ensure<uint32_t>(claim_words);
            d_live_def_idx = P.live_def_idx.ensure<uint32_t>(h_n_def_pre);
            HIP_CHECK(hipMemsetAsync(d_def_claimed, 0, sizeof(uint32_t) * claim_words));
            HIP_CHECK(hipMemsetAsync(d_bumps + 22, 0, sizeof(uint32_t)));
        }

        // Zero [6]=q_tail, [7]=cand_cnt, [8]=found_cnt, [9]=next_cand, [10]=dup_cnt + d_live_cnt
        HIP_CHECK(hipMemsetAsync(d_bumps + 6, 0, sizeof(uint32_t) * 5));
        HIP_CHECK(hipMemsetAsync(d_live_cnt, 0, sizeof(uint32_t) * (num_tus + 1)));

        // Fused raw-job compaction + exact-range d_sym_map clear + BFS root seed!
        k_compact_and_seed_d<<<num_tus, 256>>>(
            d_raw_jobs, d_fcnt, d_foff, num_tus, MAX_JOBS_TU, MAX_SYMS_TU,
            d_tus, d_envs, d_flat_raw, d_sym_map, d_job_alive, d_bfs_queue, d_bumps + 6);

        uint32_t q_head = 0, q_tail = 0;
        HIP_CHECK(hipMemcpy(&q_tail, d_bumps + 6, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (tr) HIP_CHECK(hipEventRecord(se_1));

        // Monotonic flat-queue BFS (zero per-iter hipMemset, zero-stack 128-thread/func block!)
        // Simultaneously claims ONLY live/called DeferredFuncDecls into d_live_def_idx[]!
        for (int iter = 0; iter < 32 && q_head < q_tail; iter++) {
            uint32_t front_cnt = q_tail - q_head;
            bfs_iters++;
            k_reach_expand_block<<<front_cnt, 128>>>(
                ts, pch_ts, d_flat_raw, d_envs, d_sym_map, MAX_SYMS_TU,
                d_bfs_queue + q_head, front_cnt, d_job_alive, d_bfs_queue, d_bumps + 6,
                d_def_claimed, d_live_def_idx, d_bumps + 22, h_n_def_pre);
            q_head = q_tail;
            HIP_CHECK(hipMemcpy(&q_tail, d_bumps + 6, sizeof(uint32_t), hipMemcpyDeviceToHost));
        }
        bfs_alive = q_tail;
        if (tr) HIP_CHECK(hipEventRecord(se_2));

        // LAZY Phase 3B-Func: parse signatures ONLY for live/called deferred funcs (~4% of raw!)
        if (h_n_def_pre > 0u) {
            HIP_CHECK(hipMemcpy(&n_live_def, d_bumps + 22, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (n_live_def > h_n_def_pre) n_live_def = h_n_def_pre;
            if (n_live_def > 0u) {
                uint32_t n_chunks = (n_live_def + 31u) >> 5;
                uint32_t fg = (n_chunks < sm_cnt * 16u) ? n_chunks : (sm_cnt * 16u);
                k_decl_deferred_funcs_lazy<<<fg, 32>>>(
                    ts, d_deferred, d_live_def_idx, n_live_def, h_n_def_pre, d_envs, d_flat_raw, d_foff);
            }
        }
        if (tr) HIP_CHECK(hipEventRecord(se_2f));

        // 3-Stage Zero-Stack-Overhead Classifier on ONLY `bfs_alive` functions (~55K vs 3.04M!)
        // Deduplicates PCH functions across all TUs -> evaluates each unique PCH helper ONCE instead of 400x!
        uint32_t n_cands_p1 = 0u;
        uint32_t n_dups0 = 0u;
        PchClsMemo* d_pch_memo = pch_ts.d_src ? P.pch_memo.ensure<PchClsMemo>(PCH_CLS_MEMO_CAP) : nullptr;
        if (d_pch_memo) HIP_CHECK(hipMemsetAsync(d_pch_memo, 0, sizeof(PchClsMemo) * PCH_CLS_MEMO_CAP));
        if (tr) HIP_CHECK(hipMemsetAsync(d_bumps + 11, 0, sizeof(uint32_t) * 4));
        if (bfs_alive > 0u) {
            // Reuse d_keys_in / d_keys_out / d_vals_in as zero-alloc scratch (untouched until k_reach_compact_live!)
            uint32_t* d_cand_slots    = d_keys_in;
            uint32_t* d_pch_dups      = d_keys_out;
            uint32_t* d_pch_dup_slots = d_vals_in;

            uint32_t bg = (bfs_alive + 127u) / 128u;
            k_classify_trivial<<<bg, 128>>>(ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs);
            k_classify_filter<<<bg, 128>>>(
                ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs,
                d_const_cands, d_cand_slots, d_bumps + 7,
                d_pch_memo, d_pch_dups, d_pch_dup_slots, d_bumps + 10, 0u);
            uint32_t h_cd[4] = {};
            HIP_CHECK(hipMemcpy(h_cd, d_bumps + 7, sizeof(uint32_t) * 4, hipMemcpyDeviceToHost));
            n_const_cands = h_cd[0];
            n_dups0       = h_cd[3];
            if (tr) HIP_CHECK(hipEventRecord(se_c1));
            if (n_const_cands > 0u) {
                k_match_cand_parens<<<(n_const_cands + 63u) / 64u, 64>>>(
                    ts, pch_ts, d_flat_raw, d_const_cands, n_const_cands);
                uint32_t cw = (n_const_cands < sm_cnt * 8u) ? n_const_cands : (sm_cnt * 8u);
                k_classify_const_eval<<<cw, 1>>>(
                    ts, pch_ts, d_flat_raw, d_const_cands, d_cand_slots, n_const_cands,
                    d_bumps + 9, d_envs, d_pch_memo, d_bumps + 8, tr ? (d_bumps + 11) : nullptr);
                HIP_CHECK(hipMemcpy(&n_const_found, d_bumps + 8, sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (n_const_found > 0u) {
                    if (n_dups0 > 0u && d_pch_memo) {
                        k_classify_scatter_pch<<<(n_dups0 + 127u) / 128u, 128>>>(
                            d_flat_raw, d_pch_dups, d_pch_dup_slots, n_dups0, d_pch_memo, d_envs);
                    }
                    // Pass 1: re-filter ONLY functions calling at least one is_inline_asm==2 helper!
                    HIP_CHECK(hipMemsetAsync(d_bumps + 7, 0, sizeof(uint32_t) * 4));
                    if (d_pch_memo) HIP_CHECK(hipMemsetAsync(d_pch_memo, 0, sizeof(PchClsMemo) * PCH_CLS_MEMO_CAP));
                    k_classify_filter<<<bg, 128>>>(
                        ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs,
                        d_const_cands, d_cand_slots, d_bumps + 7,
                        d_pch_memo, d_pch_dups, d_pch_dup_slots, d_bumps + 10, 1u);
                    uint32_t h_cd1[4] = {};
                    HIP_CHECK(hipMemcpy(h_cd1, d_bumps + 7, sizeof(uint32_t) * 4, hipMemcpyDeviceToHost));
                    n_cands_p1 = h_cd1[0];
                    uint32_t n_dups1 = h_cd1[3];
                    if (n_cands_p1 > 0u) {
                        k_match_cand_parens<<<(n_cands_p1 + 63u) / 64u, 64>>>(
                            ts, pch_ts, d_flat_raw, d_const_cands, n_cands_p1);
                        uint32_t cw1 = (n_cands_p1 < sm_cnt * 8u) ? n_cands_p1 : (sm_cnt * 8u);
                        k_classify_const_eval<<<cw1, 1>>>(
                            ts, pch_ts, d_flat_raw, d_const_cands, d_cand_slots, n_cands_p1,
                            d_bumps + 9, d_envs, d_pch_memo, d_bumps + 8, tr ? (d_bumps + 11) : nullptr);
                        if (n_dups1 > 0u && d_pch_memo) {
                            k_classify_scatter_pch<<<(n_dups1 + 127u) / 128u, 128>>>(
                                d_flat_raw, d_pch_dups, d_pch_dup_slots, n_dups1, d_pch_memo, d_envs);
                        }
                    }
                }
            }
            if (tr) HIP_CHECK(hipEventRecord(se_c2));
            if (compile_flags & CF_KERNEL_MODEL) {
                k_classify_inline4<<<bg, 128>>>(
                    ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs);
            }
            uint32_t levels = 0u, passed_on = 0u;
            for (uint32_t found = 1u; found && levels < 7u; levels++) { // gen_call() inlines up to 8 levels
                HIP_CHECK(hipMemsetAsync(d_bumps + 7, 0, sizeof(uint32_t)));
                k_classify_const_params<<<bg, 128>>>(ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs, levels == 0u, d_bumps + 7);
                HIP_CHECK(hipMemcpy(&found, d_bumps + 7, sizeof(uint32_t), hipMemcpyDeviceToHost));
                if (levels) passed_on += found;
            }
            if (tr) fprintf(stderr, "[TRACE] %u functions pass a parameter on to an asm that needs a constant, %u levels\n", passed_on, levels);
        } else if (tr) {
            HIP_CHECK(hipEventRecord(se_c1));
            HIP_CHECK(hipEventRecord(se_c2));
        }
        if (tr) HIP_CHECK(hipEventRecord(se_3));

        k_reach_prune_and_count<<<num_tus, 256>>>(
            d_flat_raw, d_foff, d_fcnt, num_tus, d_envs, d_job_alive, d_live_cnt);
        size_t tb_l = 0;
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb_l, d_live_cnt, d_live_off, num_tus + 1));
        d_tmp = P.prim_tmp.ensure<uint8_t>(tb_l + 16);
        HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb_l, d_live_cnt, d_live_off, num_tus + 1));
        HIP_CHECK(hipMemcpy(&total_funcs, d_live_off + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));
        if (tr) HIP_CHECK(hipEventRecord(se_4));

        uint32_t live_alloc = total_funcs ? total_funcs : 1;
        d_jobs = P.jobs.ensure<FuncJob>(live_alloc);
        k_reach_compact_live<<<num_tus, 256>>>(
            d_flat_raw, d_foff, d_fcnt, d_live_off, d_live_cnt, num_tus,
            d_job_alive, d_tus, d_jobs, d_keys_in, d_vals_in);
        if (tr) HIP_CHECK(hipEventRecord(se_5));
    } else if (tr) {
        HIP_CHECK(hipEventRecord(se_1)); HIP_CHECK(hipEventRecord(se_2)); HIP_CHECK(hipEventRecord(se_2f));
        HIP_CHECK(hipEventRecord(se_c1)); HIP_CHECK(hipEventRecord(se_c2));
        HIP_CHECK(hipEventRecord(se_3)); HIP_CHECK(hipEventRecord(se_4));
        HIP_CHECK(hipEventRecord(se_5));
    }
    prof.total_funcs = total_funcs;

    if (total_funcs > 1) {
        size_t tb_s = 0;
        HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(nullptr, tb_s, d_keys_in, d_keys_out, d_vals_in, d_vals_out, total_funcs));
        d_tmp = P.prim_tmp.ensure<uint8_t>(tb_s + 16);
        HIP_CHECK(hipcub::DeviceRadixSort::SortPairsDescending(d_tmp, tb_s, d_keys_in, d_keys_out, d_vals_in, d_vals_out, total_funcs));
    } else if (total_funcs == 1) {
        HIP_CHECK(hipMemcpy(d_vals_out, d_vals_in, sizeof(uint32_t), hipMemcpyDeviceToDevice));
    }
    if (tr) HIP_CHECK(hipEventRecord(se_6));
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_func_sort_ms = fms;
    if (tr) {
        float m1=0, m2=0, m2f=0, m3=0, m4=0, m5=0, m6=0, mc1=0, mc2=0, mc3=0;
        hipEventElapsedTime(&m1, se_0, se_1); hipEventElapsedTime(&m2, se_1, se_2);
        hipEventElapsedTime(&m2f, se_2, se_2f);
        hipEventElapsedTime(&m3, se_2f, se_3); hipEventElapsedTime(&m4, se_3, se_4);
        hipEventElapsedTime(&m5, se_4, se_5); hipEventElapsedTime(&m6, se_5, se_6);
        hipEventElapsedTime(&mc1, se_2f, se_c1); hipEventElapsedTime(&mc2, se_c1, se_c2);
        hipEventElapsedTime(&mc3, se_c2, se_3);
        uint32_t st[4] = {};
        HIP_CHECK(hipMemcpy(st, d_bumps + 11, sizeof(uint32_t) * 4, hipMemcpyDeviceToHost));
        char sfn[96] = "-";
        if (st[0] > 0 && st[1] < num_tus && st[2] < MAX_SYMS_TU) {
            SymRec sr{};
            HIP_CHECK(hipMemcpy(&sr, h_envs[st[1]].syms + st[2], sizeof(SymRec), hipMemcpyDeviceToHost));
            uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
            if (nl > 0 && !(sr.name_off & 0xC0000000u)) {
                HIP_CHECK(hipMemcpy(sfn, ts.d_src + sr.name_off, nl, hipMemcpyDeviceToHost)); sfn[nl] = 0;
            } else if (nl > 0 && (sr.name_off & 0x40000000u) && pch_ts.d_src) {
                HIP_CHECK(hipMemcpy(sfn, pch_ts.d_src + (sr.name_off & 0x3FFFFFFFu), nl, hipMemcpyDeviceToHost)); sfn[nl] = 0;
            }
        }
        fprintf(stderr, "[TRACE] Sort done (%.2fms [comp+seed=%.2f bfs=%.2f(it=%d,vis=%u) lazy3Bf=%.2f(n=%u/%u) cls=%.2f(f=%.2f ev=%.2f i4=%.2f c0=%u fnd=%u slow=%uKclk@tu=%u:%s(t=%u)) prune=%.2f compLive=%.2f rsort=%.2f] raw=%u live=%u)\n",
                fms, m1, m2, bfs_iters, bfs_alive, m2f, n_live_def, h_n_def_pre, m3, mc1, mc2, mc3, n_const_cands, n_const_found, st[0], st[1], sfn, st[3], m4, m5, m6, raw_total, total_funcs);
        fflush(stderr);
        hipEventDestroy(se_0); hipEventDestroy(se_1); hipEventDestroy(se_2); hipEventDestroy(se_2f);
        hipEventDestroy(se_3); hipEventDestroy(se_4); hipEventDestroy(se_5);
        hipEventDestroy(se_6); hipEventDestroy(se_c1); hipEventDestroy(se_c2);
    }

    auto full_tables = [&]() -> uint32_t {
        HIP_CHECK(hipMemcpy(h_envs.data(), d_envs, sizeof(TuEnv) * num_tus, hipMemcpyDeviceToHost));
        uint32_t full = 0;
        for (const TuEnv& e : h_envs) { full |= tu_full_tables(e); tu_table_needs(e, scale.need); }
        return full;
    };
    if (uint32_t full = full_tables()) return full;
    uint32_t most_asm = 0u;
    for (const TuEnv& env : h_envs) most_asm = std::max(most_asm, env.num_top_asms ? env.asm_text_used : 0u);
    auto mark_asm_names = [&]() {
        const uint32_t per_file = std::max(1u, std::min(most_asm / 16384u, 1024u / num_tus));
        if (most_asm) k_post_ir_asm_names<<<num_tus * per_file, 128>>>(ts.d_src, d_envs, num_tus, per_file);
    };
    if (report_bad_init(h_envs, ts.d_src, pch_ts.d_src, out)) return 0u;

    // Clear sym_hash_ro right before ParseIR (Sort/ConstEval benefited from L1-cached read-only sym_hash!)
    k_clear_sym_hash_ro<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus);

    // ========================================================
    // Kernel D1: Zero-Divergence 1-Warp-Per-Function Parser -> Compact GPU IR Arena
    // ========================================================
    uint32_t job_alloc = total_funcs ? total_funcs : 1;
    const char* limit = getenv("HIP_CC_OPT_LIMIT"); // see ir_left_out()
    const uint32_t opt_limit = limit ? (uint32_t)strtoul(limit, nullptr, 10) : UINT32_MAX;
    uint64_t exact_ir_need = 0;
    uint64_t exact_rel_need = 0;
    if (total_funcs > 0) {
        uint32_t* d_sum_toks = d_bumps + 10;
        size_t tb_r = 0;
        HIP_CHECK(hipcub::DeviceReduce::Sum(nullptr, tb_r, d_keys_in, d_sum_toks, total_funcs));
        d_tmp = P.prim_tmp.ensure<uint8_t>(tb_r + 16);
        HIP_CHECK(hipcub::DeviceReduce::Sum(d_tmp, tb_r, d_keys_in, d_sum_toks, total_funcs));
        uint32_t sum_toks = 0;
        HIP_CHECK(hipMemcpy(&sum_toks, d_sum_toks, sizeof(uint32_t), hipMemcpyDeviceToHost));
        exact_ir_need  = (uint64_t)sum_toks * 6ULL + (uint64_t)total_funcs * 1536ULL + 8ULL * 1024 * 1024;
        exact_rel_need = (uint64_t)sum_toks / 2ULL + (uint64_t)total_funcs * 64ULL  + 4096ULL;
    }
    exact_ir_need *= scale.mul[TBL_IR];
    exact_rel_need *= scale.mul[TBL_RELOCS];
    uint64_t max_ir_cap      = scale.mul[TBL_IR] * ((gpu_dev_info().vram_bytes >= (20ULL << 30)) ? (256ULL * 1024 * 1024) : (144ULL * 1024 * 1024));
    uint32_t IR_ARENA_CAP    = (exact_ir_need  < 4ULL * 1024 * 1024) ? (4u * 1024u * 1024u) :
                               ((exact_ir_need  > max_ir_cap) ? (uint32_t)max_ir_cap : (uint32_t)exact_ir_need);
    const uint32_t cs = scale.mul[TBL_CODE], rs = scale.mul[TBL_RELOCS];
    uint64_t est_code_cap    = cs * ((uint64_t)total_funcs * 4096ULL + 16ULL * 1024 * 1024);
    uint32_t CODE_ARENA_CAP  = (est_code_cap < 64ULL * 1024 * 1024) ? (64u * 1024u * 1024u) :
                               ((est_code_cap > cs * 256ULL * 1024 * 1024) ? (cs * 256u * 1024u * 1024u) : (uint32_t)est_code_cap);
    uint32_t RELOC_ARENA_CAP = (exact_rel_need < 2ULL * 1024 * 1024) ? (2u * 1024u * 1024u) :
                               ((exact_rel_need > rs * 16ULL * 1024 * 1024) ? (rs * 16u * 1024u * 1024u) : (uint32_t)exact_rel_need);

    IrOp*       d_ir_arena = P.ir_arena.ensure<IrOp>(IR_ARENA_CAP);
    IrFuncMeta* d_meta     = P.meta.ensure<IrFuncMeta>(job_alloc);
    auto ir_finish = [&]() {
        HIP_CHECK(hipMemsetAsync(d_bumps + 6, 0, sizeof(uint32_t)));
        const uint32_t blocks = std::max(1u, std::min((total_funcs + 1u) / 2u, sm_cnt * 8u)); // as for k_ir_optimize
        k_ir_finish<<<blocks, 64>>>(d_jobs, d_envs, total_funcs, opt_limit, d_ir_arena, d_meta, d_bumps + 6, P.flow_scratch.ensure<uint8_t>((size_t)blocks * 2u * FLOW_SCRATCH_BYTES));
    };
    HIP_CHECK(hipMemsetAsync(d_bumps, 0, sizeof(uint32_t) * 6));
    HIP_CHECK(hipMemsetAsync(d_bumps + 9, 0, sizeof(uint32_t)));

    // Multi-warp-per-block (2 warps/block x 8-10 blocks/SM = 16-20 warps/SM on all cores)
    uint32_t parse_wps = 20u;
    if (const char* wps_env = getenv("HIP_CC_PARSE_WPS")) {
        int v = atoi(wps_env);
        if (v >= 2 && v <= 24) parse_wps = (uint32_t)v;
    }
    uint32_t parse_lpw = 1u;
    if (const char* lpw_env = getenv("HIP_CC_PARSE_LPW")) {
        int v = atoi(lpw_env);
        if (v >= 1 && v <= 8) parse_lpw = (uint32_t)v;
    }
    // Larger tables for huge functions: fewer workers, so that they still fit in 2 GB.
    uint32_t table_mul            = scale.mul[TBL_FUNC];
    const size_t   scratch_stride = FuncScratch::stride(table_mul);
    uint32_t max_parse_w = sm_cnt * parse_wps;
    if (table_mul > 1u) max_parse_w = std::max(PAR_MAX_FUNCS, std::min(max_parse_w, (uint32_t)((2ull << 30) / scratch_stride)));
    uint32_t num_workers = (total_funcs < max_parse_w) ? total_funcs : max_parse_w;
    if (num_workers < 1) num_workers = 1;
    uint32_t scratch_cnt = (num_workers < PAR_MAX_FUNCS) ? PAR_MAX_FUNCS : num_workers;
    if (scratch_cnt & 1u) scratch_cnt++;
    FuncScratch* d_scratches = (FuncScratch*)P.scratches.ensure<char>(scratch_cnt * parse_lpw * scratch_stride);
    static const bool poison = getenv("HIP_CC_POISON") != nullptr;
    if (poison) k_poison<<<256, 256>>>((uint32_t*)d_scratches, scratch_cnt * parse_lpw * scratch_stride / 4u);
    uint32_t* d_sm_heavy = P.sm_heavy.ensure<uint32_t>(264);
    HIP_CHECK(hipMemsetAsync(d_sm_heavy, 0, sizeof(uint32_t) * 264));
    uint32_t* d_heavy_armed = d_sm_heavy + 128;

    const uint32_t max_warp_blocks = sm_cnt * 8u;
    uint32_t warp_blocks = ((total_funcs + 3u) / 4u < max_warp_blocks) ? ((total_funcs + 3u) / 4u) : max_warp_blocks;
    if (warp_blocks < 1) warp_blocks = 1;

    uint32_t* d_par_ctrl = P.par_ctrl.ensure<uint32_t>(10); // [0]=n_par_funcs [1]=n_par_chunks [2]=sw [3]=if [4]=seq [5]=has_asm [6]=n_fb [7]=n_heavy_unsplit [8]=prune_chg [9]=n_def_static
    HIP_CHECK(hipMemsetAsync(d_par_ctrl, 0, sizeof(uint32_t) * 10));
    uint32_t* d_job_par_id = P.job_par_id.ensure<uint32_t>(job_alloc);
    HIP_CHECK(hipMemsetAsync(d_job_par_id, 0xFF, sizeof(uint32_t) * job_alloc));
    const uint32_t max_par_chunks = 8192u;
    ParFuncDesc*             d_par_funcs    = nullptr;
    ParChunkResult*          d_par_chunks   = nullptr;
    uint32_t*                d_par_fallback = nullptr;
    uint32_t*                d_solo_ids     = nullptr;
    uint32_t*                d_solo_toks    = nullptr;
    DeferredLocalStaticInit* d_def_static   = nullptr;
    const bool enable_par_split = (getenv("HIP_CC_NO_PAR_SPLIT") == nullptr) && (total_funcs > 0);
    {
        uint32_t fb_words = (PAR_MAX_FUNCS + SOLO_MAX_ITEMS * 2u + 3u) & ~3u;
        uint32_t ds_words = (uint32_t)((sizeof(DeferredLocalStaticInit) * DEF_STATIC_CAP + 3u) / 4u);
        d_par_fallback = P.par_fallback.ensure<uint32_t>(fb_words + ds_words);
        d_def_static   = reinterpret_cast<DeferredLocalStaticInit*>(d_par_fallback + fb_words);
        if (enable_par_split) {
            d_par_funcs  = P.par_funcs.ensure<ParFuncDesc>(PAR_MAX_FUNCS);
            d_par_chunks = P.par_chunks.ensure<ParChunkResult>(max_par_chunks);
            d_solo_ids   = d_par_fallback + PAR_MAX_FUNCS;
            d_solo_toks  = d_par_fallback + PAR_MAX_FUNCS + SOLO_MAX_ITEMS;
        }
    }

    uint32_t* d_par_sched = P.par_sched.ensure<uint32_t>(32u + PAR_MAX_FUNCS * 2u);
    HIP_CHECK(hipMemset(d_par_sched, 0, sizeof(uint32_t) * (32u + PAR_MAX_FUNCS * 2u)));
    uint32_t* d_skel_order = d_par_sched + 32u + PAR_MAX_FUNCS;

    const bool enable_icf = (getenv("HIP_CC_NO_ICF") == nullptr) && (num_tus > 1u) && (total_funcs > 0u);
    IcfHtEntry* d_icf_ht      = nullptr;
    uint64_t*   d_icf_keys    = nullptr;
    uint32_t*   d_icf_canon   = nullptr;
    uint8_t*    d_icf_has_dup = nullptr;
    uint8_t*    d_icf_ok      = nullptr;
    uint32_t*   d_icf_fb      = nullptr;
    uint32_t*   d_icf_stats   = nullptr; // [0]=pch_dups [1]=nonpch_dups [2]=fb_cnt
    if (enable_icf) {
        d_icf_ht      = P.icf_ht.ensure<IcfHtEntry>(ICF_HT_CAP);
        d_icf_keys    = P.icf_keys.ensure<uint64_t>(job_alloc * 2u);
        d_icf_canon   = P.icf_canon.ensure<uint32_t>(job_alloc);
        d_icf_has_dup = P.icf_has_dup.ensure<uint8_t>(job_alloc);
        d_icf_ok      = P.icf_ok.ensure<uint8_t>(job_alloc);
        d_icf_fb      = P.icf_fb.ensure<uint32_t>(job_alloc);
        d_icf_stats   = P.icf_stats.ensure<uint32_t>(4u);
        HIP_CHECK(hipMemsetAsync(d_icf_ht,      0, sizeof(IcfHtEntry) * ICF_HT_CAP));
        HIP_CHECK(hipMemsetAsync(d_icf_has_dup, 0, sizeof(uint8_t) * job_alloc));
        HIP_CHECK(hipMemsetAsync(d_icf_ok,      0, sizeof(uint8_t) * job_alloc));
        HIP_CHECK(hipMemsetAsync(d_icf_stats,   0, sizeof(uint32_t) * 4u));
    }

    ParseTraceRec* d_ptr = tr ? P.parse_trace.ensure<ParseTraceRec>(1) : nullptr;
    if (tr) HIP_CHECK(hipMemsetAsync(d_ptr, 0, sizeof(ParseTraceRec)));
    hipEvent_t pe_plan = nullptr, pe_skel = nullptr, pe_main = nullptr, pe_st = nullptr, pe_flow = nullptr;
    if (tr) {
        HIP_CHECK(hipEventCreate(&pe_plan)); HIP_CHECK(hipEventCreate(&pe_skel));
        HIP_CHECK(hipEventCreate(&pe_main)); HIP_CHECK(hipEventCreate(&pe_st)); HIP_CHECK(hipEventCreate(&pe_flow));
    }
    uint32_t h_par_ctrl[10] = {};
    uint32_t h_icf_stats[4] = {};
    HIP_CHECK(hipEventRecord(P.ev0));
    uint32_t* d_owners = P.data_owners.ensure<uint32_t>((size_t)num_tus * MAX_DATA_TU / 4u);
    if (total_funcs > 0) {
        const TuEnv* d_pch_envs_ptr = use_pch ? (const TuEnv*)pch->d_pch_envs : nullptr;
        uint32_t icf_blocks = (total_funcs + 255u) / 256u;

        // 0. Cross-TU GPU ICF (PCH O(1) + Non-PCH static inline 128-bit dedup) before matching parentheses
        if (enable_icf) {
            k_icf_claim<<<icf_blocks, 256>>>(
                ts, pch_ts, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, total_funcs, d_icf_ht, d_icf_keys);
            k_icf_assign<<<icf_blocks, 256>>>(
                d_jobs, total_funcs, d_icf_ht, d_icf_keys, d_job_par_id, d_icf_canon, d_icf_has_dup, d_icf_stats);
        }

        if (tr) HIP_CHECK(hipEventRecord(pe_skel)); // pe_skel times ICF

        // 1. Match parentheses in all functions but duplicates + detect wave-wide TK_ASM!
        k_match_func_parens<<<warp_blocks, 128>>>(
            ts, pch_ts, d_envs, d_jobs, d_vals_out, d_job_par_id, total_funcs, d_bumps + 9, d_par_ctrl + 5);
        if (bfs_alive > 0u && d_bfs_queue) {
            k_match_inline_helper_parens<<<(bfs_alive + 255u) / 256u, 256>>>(
                ts, pch_ts, d_flat_raw, d_bfs_queue, bfs_alive, d_par_ctrl + 5);
        }
        // 3. Plan intra-function parallel splits & solo-SM candidates for top <= SOLO_MAX_ITEMS (== PAR_MAX_FUNCS) heavy functions!
        uint32_t cand_n = (total_funcs < SOLO_MAX_ITEMS) ? total_funcs : SOLO_MAX_ITEMS;
        if (enable_par_split) {
            uint32_t par_min_toks   = (total_funcs > 4000u) ? 4000u : 1000u;
            uint32_t par_min_region = (total_funcs > 4000u) ? 1200u : 650u;
            k_par_plan_splits<<<cand_n, 1>>>(
                ts, pch_ts, d_jobs, d_vals_out, cand_n, par_min_toks, par_min_region,
                d_par_funcs, d_par_chunks, max_par_chunks, d_job_par_id, d_solo_ids, d_solo_toks, d_skel_order, d_par_ctrl);
        }
        if (tr) HIP_CHECK(hipEventRecord(pe_plan));
        HIP_CHECK(hipMemcpy(h_par_ctrl, d_par_ctrl, sizeof(uint32_t) * 8, hipMemcpyDeviceToHost));
        uint32_t n_par_funcs  = (h_par_ctrl[0] < PAR_MAX_FUNCS) ? h_par_ctrl[0] : PAR_MAX_FUNCS;
        uint32_t n_par_chunks = (h_par_ctrl[1] < max_par_chunks) ? h_par_ctrl[1] : max_par_chunks;
        uint32_t n_solo_total = (h_par_ctrl[7] < SOLO_MAX_ITEMS) ? h_par_ctrl[7] : SOLO_MAX_ITEMS;
        bool use_kern_parse   = ((compile_flags & CF_KERNEL_MODEL) != 0) || (h_par_ctrl[5] != 0);

        // Sort skeleton dispatch order DESCENDING by token length so heaviest skeletons ALWAYS get solo SMs first!
        if (n_par_funcs > 0u) {
            uint32_t h_ptoks[PAR_MAX_FUNCS], pord[PAR_MAX_FUNCS];
            HIP_CHECK(hipMemcpy(h_ptoks, d_skel_order, sizeof(uint32_t) * n_par_funcs, hipMemcpyDeviceToHost));
            for (uint32_t i = 0; i < n_par_funcs; i++) pord[i] = i;
            if (n_par_funcs > 1u) {
                std::sort(pord, pord + n_par_funcs, [&](uint32_t a, uint32_t b) { return h_ptoks[a] > h_ptoks[b]; });
            }
            HIP_CHECK(hipMemcpy(d_skel_order, pord, sizeof(uint32_t) * n_par_funcs, hipMemcpyHostToDevice));
        }

        // Sort solo candidates descending by token length (~0.01ms for <=256 items!)
        if (n_solo_total > 1u) {
            uint32_t h_sids[SOLO_MAX_ITEMS], h_stoks[SOLO_MAX_ITEMS];
            HIP_CHECK(hipMemcpy(h_sids,  d_solo_ids,  sizeof(uint32_t) * n_solo_total, hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(h_stoks, d_solo_toks, sizeof(uint32_t) * n_solo_total, hipMemcpyDeviceToHost));
            uint32_t ord[SOLO_MAX_ITEMS];
            for (uint32_t i = 0; i < n_solo_total; i++) ord[i] = i;
            std::sort(ord, ord + n_solo_total, [&](uint32_t a, uint32_t b) { return h_stoks[a] > h_stoks[b]; });
            uint32_t sorted_ids[SOLO_MAX_ITEMS];
            for (uint32_t i = 0; i < n_solo_total; i++) sorted_ids[i] = h_sids[ord[i]];
            HIP_CHECK(hipMemcpy(d_solo_ids, sorted_ids, sizeof(uint32_t) * n_solo_total, hipMemcpyHostToDevice));
        }

        uint32_t total_w = total_funcs + n_par_chunks;
        uint32_t main_workers = (total_w < max_parse_w) ? total_w : max_parse_w;
        if (main_workers < 2u) main_workers = 2u;
        uint32_t main_blocks = (main_workers + 1u) >> 1;
        uint32_t need_sc = main_blocks * 2u * parse_lpw;
        if (need_sc > scratch_cnt * parse_lpw) {
            d_scratches = (FuncScratch*)P.scratches.ensure<char>(need_sc * scratch_stride);
        }
        uint32_t max_solo_sms = (sm_cnt > 16u) ? 16u : (sm_cnt / 2u);
        if (const char* ss_env = getenv("HIP_CC_SOLO_SMS")) {
            int v = atoi(ss_env);
            if (v >= 0 && v <= (int)sm_cnt) max_solo_sms = (uint32_t)v;
        }
        uint32_t solo_drain_cap = 16u;
        if (const char* sd_env = getenv("HIP_CC_SOLO_DRAIN")) {
            int v = atoi(sd_env);
            if (v >= 0 && v <= (int)SOLO_MAX_ITEMS) solo_drain_cap = (uint32_t)v;
        }
        uint32_t drain_lim = (n_solo_total < solo_drain_cap) ? n_solo_total : solo_drain_cap;
        uint32_t skel_need = (n_par_funcs > 0u) ? ((n_par_funcs < (max_solo_sms >> 2)) ? n_par_funcs : (max_solo_sms >> 2)) : 0u;
        if (skel_need == 0u && n_par_funcs > 0u) skel_need = 1u;
        uint32_t want_solo = (drain_lim > skel_need) ? drain_lim : skel_need;
        uint32_t n_solo_cap = (main_blocks >= sm_cnt * 2u && max_solo_sms > 0u)
                              ? ((want_solo < max_solo_sms) ? want_solo : max_solo_sms)
                              : 0u;
        if (n_solo_cap == 0u) drain_lim = 0u;

        auto launch_parse = [&](uint32_t grid_n, uint32_t bdim, uint32_t phase, const uint32_t* fb_ptr, uint32_t n_fb) {
            if (grid_n == 0) return;
            if (use_kern_parse) {
                k_parse_to_ir<true, true><<<grid_n, bdim>>>(
                    ts, pch_ts, d_envs, d_jobs, d_vals_out, total_funcs,
                    d_bumps, d_scratches, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta,
                    sm_cnt, d_sm_heavy, d_heavy_armed, phase,
                    d_par_funcs, n_par_funcs, d_par_chunks, n_par_chunks,
                    d_job_par_id, d_solo_ids, n_solo_total, n_solo_cap, drain_lim, fb_ptr, n_fb, d_par_sched,
                    d_def_static, d_par_ctrl + 9, table_mul, d_ptr);
            } else {
                k_parse_to_ir<false, false><<<grid_n, bdim>>>(
                    ts, pch_ts, d_envs, d_jobs, d_vals_out, total_funcs,
                    d_bumps, d_scratches, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta,
                    sm_cnt, d_sm_heavy, d_heavy_armed, phase,
                    d_par_funcs, n_par_funcs, d_par_chunks, n_par_chunks,
                    d_job_par_id, d_solo_ids, n_solo_total, n_solo_cap, drain_lim, fb_ptr, n_fb, d_par_sched,
                    d_def_static, d_par_ctrl + 9, table_mul, d_ptr);
            }
        };

        // 4. FUSED Phase 1: Solo-SM Top-16 + Skeletons + Dynamic Parallel Chunks + Bulk!
        launch_parse(main_blocks, 64u, 1u, d_par_fallback, 0u);
        if (tr) HIP_CHECK(hipEventRecord(pe_main));

        // 5. Parallel 128-Thread-Per-Function IR Stitch + Rare Serial Fallback!
        if (n_par_funcs > 0) {
            k_par_stitch<<<n_par_funcs, 128>>>(
                ts.d_src, d_envs, d_jobs, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta,
                d_par_funcs, n_par_funcs, d_par_chunks, d_par_fallback, d_par_ctrl + 6);
            HIP_CHECK(hipMemcpy(&h_par_ctrl[6], d_par_ctrl + 6, sizeof(uint32_t), hipMemcpyDeviceToHost));
            uint32_t n_fb = (h_par_ctrl[6] < PAR_MAX_FUNCS) ? h_par_ctrl[6] : PAR_MAX_FUNCS;
            if (n_fb > 0) {
                HIP_CHECK(hipMemsetAsync(d_par_sched + 18u, 0, sizeof(uint32_t)));
                uint32_t fb_blks = ((n_fb + 1u) >> 1 < main_blocks) ? ((n_fb + 1u) >> 1) : main_blocks;
                if (fb_blks < 1u) fb_blks = 1u;
                k_forget_entries<<<n_fb, 64>>>(d_jobs, d_par_fallback, n_fb, d_envs);
                launch_parse(fb_blks, 64u, 2u, d_par_fallback, n_fb);
            }
        }

        // 5a. Compile the few functions that outgrew their tables or the stack again, with larger ones.
        // Only what is still too small then costs a rerun of the whole batch.
        {
            static constexpr uint32_t CAP = 4096u;
            uint32_t* d_list = P.outgrown.ensure<uint32_t>(CAP + 2u);
            const uint32_t batch_mul = table_mul;
            uint32_t stack_mul = scale.mul[TBL_STACK];
            for (;;) {
                uint32_t found[2] = {0u, 0u};
                HIP_CHECK(hipMemsetAsync(d_list + CAP, 0, sizeof(found)));
                k_find_outgrown<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, total_funcs, d_list, CAP, d_list + CAP);
                HIP_CHECK(hipMemcpy(found, d_list + CAP, sizeof(found), hipMemcpyDeviceToHost));
                if (found[0] == 0u || found[0] > CAP) break;
                if (((found[1] & 1u) && table_mul >= TableScale::max_of(TBL_FUNC)) || ((found[1] & 2u) && stack_mul >= TableScale::MAX_STACK)) break;
                if (found[1] & 1u) table_mul *= 4u;
                if (found[1] & 2u) {
                    stack_mul *= 2u;
                    HIP_CHECK(hipDeviceSetLimit(hipLimitStackSize, GPU_STACK_BYTES * stack_mul));
                    k_set_stack_bytes<<<1, 256>>>(d_envs, num_tus, GPU_STACK_BYTES * stack_mul, true);
                }
                const size_t stride = FuncScratch::stride(table_mul);
                uint32_t blks = std::min((found[0] + 1u) / 2u, (uint32_t)((1ull << 30) / (2u * stride)));
                blks = std::max(1u, std::min(blks, main_blocks));
                d_scratches = (FuncScratch*)P.scratches.ensure<char>(blks * 2u * parse_lpw * stride);
                if (poison) k_poison<<<256, 256>>>((uint32_t*)d_scratches, blks * 2u * stride / 4u);
                HIP_CHECK(hipMemsetAsync(d_par_sched + 18u, 0, sizeof(uint32_t)));
                k_forget_entries<<<found[0], 64>>>(d_jobs, d_list, found[0], d_envs);
                launch_parse(blks, 64u, 2u, d_list, found[0]);
                if (tr) fprintf(stderr, "[TRACE] %u functions compiled again: tables x%u, stack x%u\n", found[0], table_mul, stack_mul);
            }
            table_mul = batch_mul;
            d_scratches = (FuncScratch*)P.scratches.ensure<char>(scratch_cnt * parse_lpw * scratch_stride);
            if (stack_mul != scale.mul[TBL_STACK]) {
                HIP_CHECK(hipDeviceSetLimit(hipLimitStackSize, GPU_STACK_BYTES * scale.mul[TBL_STACK]));
                k_set_stack_bytes<<<1, 256>>>(d_envs, num_tus, GPU_STACK_BYTES * scale.mul[TBL_STACK], false);
            }
        }

        // 5b. Cross-TU GPU ICF Verification & Rare Fallback (ONLY for canonicals with rodata/asm/mismatched linkage!)
        if (enable_icf) {
            k_icf_verify_canons<<<warp_blocks, 128>>>(
                d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, d_ir_arena, d_meta, d_icf_has_dup, d_icf_ok, total_funcs);
            k_icf_resolve_dups<<<icf_blocks, 256>>>(
                ts.d_src, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, d_ir_arena, d_meta,
                d_icf_canon, d_icf_ok, d_icf_fb, d_icf_stats + 2u, total_funcs);
            HIP_CHECK(hipMemcpy(h_icf_stats, d_icf_stats, sizeof(uint32_t) * 3u, hipMemcpyDeviceToHost));
            uint32_t n_icf_fb = h_icf_stats[2];
            if (n_icf_fb > 0u) {
                HIP_CHECK(hipMemsetAsync(d_par_sched + 18u, 0, sizeof(uint32_t)));
                uint32_t fb_blks = ((n_icf_fb + 1u) >> 1 < main_blocks) ? ((n_icf_fb + 1u) >> 1) : main_blocks;
                if (fb_blks < 1u) fb_blks = 1u;
                k_forget_entries<<<n_icf_fb, 64>>>(d_jobs, d_icf_fb, n_icf_fb, d_envs);
                launch_parse(fb_blks, 64u, 2u, d_icf_fb, n_icf_fb);
            }
        }
        // 5c. 256-Thread-Per-Array Parallel Deferred Local Static Array Initializer (xbmdec/xpmdec/etc.)!
        {
            uint32_t h_def_static = 0u;
            HIP_CHECK(hipMemcpy(&h_def_static, d_par_ctrl + 9, sizeof(uint32_t), hipMemcpyDeviceToHost));
            uint32_t n_def_s = (h_def_static < DEF_STATIC_CAP) ? h_def_static : DEF_STATIC_CAP;
            if (n_def_s > 0u) {
                k_par_local_static_init<<<n_def_s, 256>>>(ts, pch_ts, d_envs, d_def_static, n_def_s);
            }
        }
        if (tr) HIP_CHECK(hipEventRecord(pe_st));

        // 5d. Copy functions into their callers, and remove the code that can't run or whose result is unused.
        // Linux only links after that. It takes time, so it only happens from -O1 on.
        if (compile_flags & CF_OPTIMIZE) {
            const uint32_t blocks = std::max(1u, std::min((total_funcs + 1u) / 2u, sm_cnt * 8u));
            uint8_t* d_flow = P.flow_scratch.ensure<uint8_t>((size_t)sm_cnt * 16u * FLOW_SCRATCH_BYTES);
            IrInfo* d_info = P.ir_info.ensure<IrInfo>(job_alloc);
            const uint32_t* d_canon = enable_icf ? d_icf_canon : nullptr;
            uint32_t* d_next = d_bumps + 6;
            uint32_t* d_changed = d_par_ctrl + 8;
            auto read_counter = [&](uint32_t* p) { uint32_t v = 0; HIP_CHECK(hipMemcpy(&v, p, sizeof(v), hipMemcpyDeviceToHost)); return v; };
            if (read_counter(d_bumps + 1) > IR_ARENA_CAP) return 1u << TBL_IR;
            k_ir_link<<<icf_blocks, 256>>>(ts, pch_ts, d_jobs, d_envs, d_info, total_funcs);
            for (bool again = enable_icf; again;) { // a function with its own code can be a new difference for its callers
                HIP_CHECK(hipMemsetAsync(d_changed, 0, sizeof(uint32_t)));
                k_ir_unshare<<<icf_blocks, 256>>>(ts.d_src, d_jobs, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, d_canon, d_info, total_funcs, d_changed);
                again = read_counter(d_changed) != 0u;
                if (again && read_counter(d_bumps + 1) > IR_ARENA_CAP) return 1u << TBL_IR;
            }
            k_ir_count<<<warp_blocks, 128>>>(ts.d_src, d_jobs, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_ir_arena, d_meta, d_canon, d_info, total_funcs);
            k_ir_count_data<<<num_tus, 128>>>(d_envs, num_tus, d_info, total_funcs);
            k_ir_len<<<icf_blocks, 256>>>(d_meta, d_info, total_funcs);
            // The order: a function after the ones that it copies
            HIP_CHECK(hipMemsetAsync(d_next, 0, sizeof(uint32_t)));
            k_ir_edges<<<warp_blocks, 128>>>(d_jobs, d_envs, d_ir_arena, d_meta, d_canon, d_info, total_funcs, d_next, nullptr);
            const uint32_t num_edges = read_counter(d_next);
            uint32_t* d_edges = P.ir_edges.ensure<uint32_t>((size_t)num_edges * 2u + 2u);
            uint32_t* d_level = P.ir_level.ensure<uint32_t>((size_t)job_alloc * 5u);
            uint32_t *d_key = d_level + job_alloc, *d_job = d_key + job_alloc, *d_key_out = d_job + job_alloc, *d_order = d_key_out + job_alloc;
            HIP_CHECK(hipMemsetAsync(d_next, 0, sizeof(uint32_t)));
            HIP_CHECK(hipMemsetAsync(d_level, 0, sizeof(uint32_t) * total_funcs));
            if (num_edges) {
                k_ir_edges<<<warp_blocks, 128>>>(d_jobs, d_envs, d_ir_arena, d_meta, d_canon, d_info, total_funcs, d_next, d_edges);
                for (uint32_t c = 1u; c;) {
                    HIP_CHECK(hipMemsetAsync(d_changed, 0, sizeof(uint32_t)));
                    for (int k = 0; k < 4; k++) k_ir_level<<<std::min((num_edges + 255u) / 256u, sm_cnt * 8u), 256>>>(d_edges, num_edges, d_level, d_changed);
                    c = read_counter(d_changed);
                }
            }
            k_ir_order<<<icf_blocks, 256>>>(d_meta, d_level, d_info, d_key, d_job, total_funcs);
            size_t tb = 0;
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(nullptr, tb, d_key, d_key_out, d_job, d_order, (int)total_funcs));
            HIP_CHECK(hipcub::DeviceRadixSort::SortPairs(P.prim_tmp.ensure<uint8_t>(tb + 16), tb, d_key, d_key_out, d_job, d_order, (int)total_funcs));

            static const bool old_way = getenv("HIP_CC_OLD_OPT") != nullptr; // -O1 with the optimizer of -O2, to compare
            if (!(compile_flags & CF_REWRITE) && !old_way) {
                const FlatOptimize flat{ts.d_src, d_jobs, d_envs, d_pch_envs_ptr, d_tu_pch_id, total_funcs, d_order, d_key_out, d_edges, num_edges, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, d_canon,
                                        enable_icf ? d_icf_ok : nullptr, d_info, [&](size_t bytes) { return P.flow_scratch.ensure<uint8_t>(bytes); }, sm_cnt * 8u, getenv("HIP_CC_NO_INLINE") == nullptr, tr};
                if (!ir_optimize_flat(flat)) return 1u << TBL_IR;
            } else {
                FlowTrace* d_flow_trace = tr ? P.flow_trace.ensure<FlowTrace>(1) : nullptr;
                if (tr) HIP_CHECK(hipMemset(d_flow_trace, 0, sizeof(FlowTrace)));
                HIP_CHECK(hipMemsetAsync(d_next, 0, sizeof(uint32_t)));
                k_ir_optimize<<<blocks, 64>>>(ts.d_src, d_jobs, d_order, d_envs, d_pch_envs_ptr, d_tu_pch_id, total_funcs, d_next, d_ir_arena, d_bumps + 1, IR_ARENA_CAP, d_meta, d_canon,
                                              enable_icf ? d_icf_ok : nullptr, d_info, d_flow, getenv("HIP_CC_NO_INLINE") == nullptr, opt_limit, d_flow_trace);
                if (read_counter(d_bumps + 1) > IR_ARENA_CAP) return 1u << TBL_IR;
                if (tr) {
                    FlowTrace t{};
                    HIP_CHECK(hipMemcpy(&t, d_flow_trace, sizeof(t), hipMemcpyDeviceToHost));
                    fprintf(stderr, "  [TRACE-FLOW] slowest: %u Kclk (follow %u, unused %u, waited %u), %u ops, %u steps, %u labels, %u slots; all: %u Mclk, %u calls\n",
                            t.kclk, t.run_kclk, t.unused_kclk, t.wait_kclk, t.ops, t.steps, t.labels, t.slots, t.total_mclk, num_edges);
                }
            }
            if (!(compile_flags & CF_REWRITE)) ir_finish();
            if (enable_icf) k_ir_sync_copies<<<icf_blocks, 256>>>(d_jobs, d_meta, d_canon, total_funcs);
        }
        if (tr) HIP_CHECK(hipEventRecord(pe_flow));

        // 6. Warp-Parallel Global Post-IR Dead `static inline` Pruning on all cores
        mark_asm_names();
        k_post_ir_seed<<<num_tus, 128>>>(d_owners, d_all_data, ts.d_src, d_tus, d_envs, d_jobs, num_tus);
        uint32_t mark_blocks = (total_funcs + 255u) / 256u;
        for (;;) {
            k_post_ir_scan<<<warp_blocks, 128>>>(
                d_owners, d_all_data, ts.d_src, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, d_ir_arena, d_meta,
                enable_icf ? d_icf_canon : nullptr, enable_icf ? d_icf_ok : nullptr, total_funcs);
            HIP_CHECK(hipMemsetAsync(d_par_ctrl + 8, 0, sizeof(uint32_t)));
            k_post_ir_data<<<num_tus, 128>>>(d_envs, d_owners, d_all_data, num_tus, d_par_ctrl + 8);
            k_post_ir_mark<<<mark_blocks, 256>>>(d_envs, d_jobs, total_funcs, d_par_ctrl + 8);
            uint32_t h_chg = 0;
            HIP_CHECK(hipMemcpy(&h_chg, d_par_ctrl + 8, sizeof(uint32_t), hipMemcpyDeviceToHost));
            if (!h_chg) break;
        }
        if (enable_icf) {
            k_icf_mark_keep<<<icf_blocks, 256>>>(d_jobs, d_icf_canon, total_funcs);
        }
        k_post_ir_finalize<<<num_tus, 128>>>(d_tus, d_envs, d_jobs, d_meta, num_tus);
    } else {
        mark_asm_names();
        k_post_ir_seed<<<num_tus, 128>>>(d_owners, d_all_data, ts.d_src, d_tus, d_envs, d_jobs, num_tus); // tables still use names
        k_post_ir_data<<<num_tus, 128>>>(d_envs, d_owners, d_all_data, num_tus, d_par_ctrl + 8);
    }
    k_post_ir_drop_data<<<num_tus, 128>>>(d_envs, num_tus);
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_func_parse_ir_ms = fms;
    if (tr) {
        float mp = 0, ms = 0, mm = 0, mst = 0, mfl = 0, mpr = 0;
        if (total_funcs > 0) {
            HIP_CHECK(hipEventElapsedTime(&ms, P.ev0, pe_skel));      // ICF
            HIP_CHECK(hipEventElapsedTime(&mp, pe_skel, pe_plan));    // Match + Plan
            HIP_CHECK(hipEventElapsedTime(&mm, pe_plan, pe_main));    // Fused Main
            HIP_CHECK(hipEventElapsedTime(&mst, pe_main, pe_st));     // Stitch + ICF verify
            HIP_CHECK(hipEventElapsedTime(&mfl, pe_st, pe_flow));     // Dead code
            HIP_CHECK(hipEventElapsedTime(&mpr, pe_flow, P.ev1));     // Post-IR prune
        }
        hipEventDestroy(pe_plan); hipEventDestroy(pe_skel);
        hipEventDestroy(pe_main); hipEventDestroy(pe_st); hipEventDestroy(pe_flow);
        ParseTraceRec pt{};
        HIP_CHECK(hipMemcpy(&pt, d_ptr, sizeof(ParseTraceRec), hipMemcpyDeviceToHost));
        char fnm[96] = "?";
        if (pt.tu_id < num_tus && pt.sym_id < MAX_SYMS_TU) {
            SymRec sr{};
            HIP_CHECK(hipMemcpy(&sr, h_envs[pt.tu_id].syms + pt.sym_id, sizeof(SymRec), hipMemcpyDeviceToHost));
            uint32_t nl = sr.name_len < 95 ? sr.name_len : 95;
            if (nl > 0 && !(sr.name_off & 0xC0000000u)) {
                HIP_CHECK(hipMemcpy(fnm, ts.d_src + sr.name_off, nl, hipMemcpyDeviceToHost));
                fnm[nl] = 0;
            } else if (nl > 0 && (sr.name_off & 0x40000000u) && pch_ts.d_src) {
                HIP_CHECK(hipMemcpy(fnm, pch_ts.d_src + (sr.name_off & 0x3FFFFFFFu), nl, hipMemcpyDeviceToHost));
                fnm[nl] = 0;
            }
        }
        int occ_blks = 0;
        if (((compile_flags & CF_KERNEL_MODEL) == 0 && h_par_ctrl[5] == 0)) {
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blks, k_parse_to_ir<false, false>, 64, 0);
        } else {
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blks, k_parse_to_ir<true, true>, 64, 0);
        }
        fprintf(stderr, "[TRACE] ParseIR done (%.2fms [plan=%.2f skel=%.2f main=%.2f st=%.2f flow=%.2f pr=%.2f] par=%u(sw=%u,if=%u,seq=%u) ch=%u fb=%u c99=%u occ=%d slow_fn=%uKclk@tu=%u:%s(%u toks -> %u ir))\n",
                fms, mp, ms, mm, mst, mfl, mpr, h_par_ctrl[0], h_par_ctrl[2], h_par_ctrl[3], h_par_ctrl[4],
                h_par_ctrl[1], h_par_ctrl[6], (((compile_flags & CF_KERNEL_MODEL) == 0 && h_par_ctrl[5] == 0) ? 1u : 0u),
                occ_blks, pt.max_kclk, pt.tu_id, fnm, pt.tok_len, pt.ir_len);
        fprintf(stderr, "  [PROF-PARSE] const=%lluK(%u) inval=%lluK(%u,%utoks) inl=%lluK(i1=%u,i4=%u,%utoks) asm=%lluK(%u) rw=%lluK(%u) sym=%lluK(%u) typep=%lluK(%u)\n",
                (unsigned long long)(pt.prof.clk_const >> 10), pt.prof.cnt_const,
                (unsigned long long)(pt.prof.clk_inval >> 10), pt.prof.cnt_inval, pt.prof.toks_inval,
                (unsigned long long)(pt.prof.clk_inline >> 10), pt.prof.cnt_inl1, pt.prof.cnt_inl4, pt.prof.toks_inl,
                (unsigned long long)(pt.prof.clk_asm >> 10), pt.prof.cnt_asm,
                (unsigned long long)(pt.prof.clk_assign_rw >> 10), pt.prof.cnt_assign_rw,
                (unsigned long long)(pt.prof.clk_sym >> 10), pt.prof.cnt_sym,
                (unsigned long long)(pt.prof.clk_type_probe >> 10), pt.prof.cnt_type_probe);
        if (enable_icf && total_funcs > 0u) {
            uint32_t tot_dup = h_icf_stats[0] + h_icf_stats[1];
            uint32_t net_dup = (tot_dup > h_icf_stats[2]) ? (tot_dup - h_icf_stats[2]) : 0u;
            fprintf(stderr, "  [TRACE-ICF] pch_dup=%u nonpch_dup=%u fb=%u net_saved=%u/%u (%.1f%%)\n",
                    h_icf_stats[0], h_icf_stats[1], h_icf_stats[2], net_dup, total_funcs,
                    100.0 * (double)net_dup / (double)total_funcs);
        }
        fflush(stderr);
    }

    // ========================================================
    // Kernel D2: 32-Lane Warp-Cooperative Peephole + SMEM RegAlloc!
    // ========================================================
    OptTraceRec* d_otr = tr ? P.opt_trace.ensure<OptTraceRec>(1) : nullptr;
    if (tr) HIP_CHECK(hipMemsetAsync(d_otr, 0, sizeof(OptTraceRec)));
    HIP_CHECK(hipEventRecord(P.ev0));
    if (total_funcs > 0) {
        k_opt_regalloc<<<warp_blocks, 128>>>(
            d_jobs, d_vals_out, d_envs, ts.d_src, total_funcs, d_bumps + 4, d_ir_arena, d_meta, opt_limit, d_otr);
        if (compile_flags & CF_REWRITE) {
            ir_finish();
            if (enable_icf) k_ir_sync_copies<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, d_meta, d_icf_canon, total_funcs);
        }
    }
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_ir_opt_regalloc_ms = fms;
    if (tr) {
        OptTraceRec ot{};
        HIP_CHECK(hipMemcpy(&ot, d_otr, sizeof(OptTraceRec), hipMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE] OptRA done (%.2fms slow_opt=%uKclk@tu=%u(%u ir, nc=%u): s0=%uK s1=%uK sj=%uK cand=%uK lea=%uK rew=%uK s3=%uK)\n",
                fms, ot.max_kclk, ot.tu_id, ot.ir_len, ot.nc,
                ot.s0_kclk, ot.s1_kclk, ot.s2_setjmp_kclk, ot.s2_cand_kclk, ot.s2_lea_kclk, ot.s2_rew_kclk, ot.s3_kclk);
        fflush(stderr);
    }

    // ========================================================
    // Kernel D3: Zero-Divergence 32-Warps/SM x86-64 Lowering!
    // ========================================================
    if (uint32_t full = full_tables()) return full; // function bodies add symbols, types and data too
    if (tr) {
        std::vector<uint32_t> first(num_tus + 1u);
        HIP_CHECK(hipMemcpy(first.data(), d_foff, sizeof(uint32_t) * (num_tus + 1u), hipMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE] tables, average and most used of what each file has:");
        auto line = [&](const char* name, auto&& used, uint32_t cap) {
            uint64_t sum = 0; uint32_t most = 0;
            for (uint32_t t = 0; t < num_tus; t++) { sum += used(t); most = std::max(most, (uint32_t)used(t)); }
            fprintf(stderr, " %s %u %u/%u", name, (uint32_t)(sum / num_tus), most, cap);
        };
        line("types", [&](uint32_t t) { return h_envs[t].num_types; }, MAX_TYPES_TU);
        line("fields", [&](uint32_t t) { return h_envs[t].num_fields; }, MAX_FIELDS_TU);
        line("params", [&](uint32_t t) { return h_envs[t].num_params; }, MAX_PARAMS_TU);
        line("syms", [&](uint32_t t) { return h_envs[t].num_syms; }, MAX_SYMS_TU);
        line("rodata", [&](uint32_t t) { return h_envs[t].rodata_size; }, MAX_RODATA_TU);
        line("data", [&](uint32_t t) { return h_envs[t].data_size; }, MAX_DATA_TU);
        line("relocs", [&](uint32_t t) { return h_envs[t].num_data_relocs; }, MAX_DRELOC_TU);
        line("asm", [&](uint32_t t) { return h_envs[t].asm_text_used; }, MAX_ASM_TXT_TU);
        line("functions", [&](uint32_t t) { return first[t + 1u] - first[t]; }, MAX_JOBS_TU);
        fprintf(stderr, "\n");
    }
    if (report_bad_init(h_envs, ts.d_src, pch_ts.d_src, out)) return 0u;
    uint32_t ir_used = 0;
    HIP_CHECK(hipMemcpy(&ir_used, d_bumps + 1, sizeof(uint32_t), hipMemcpyDeviceToHost));
    if (ir_used > IR_ARENA_CAP) return 1u << TBL_IR;
    uint32_t* d_ir_to_byte  = P.ir_to_byte.ensure<uint32_t>(ir_used + 16);
    uint8_t*  d_code_arena  = P.code_arena.ensure<uint8_t>(CODE_ARENA_CAP);
    RelocRec* d_reloc_arena = P.reloc_arena.ensure<RelocRec>(RELOC_ARENA_CAP);

    HIP_CHECK(hipEventRecord(P.ev0));
    if (total_funcs > 0) {
        k_lower_x86<<<warp_blocks, 128>>>(
            d_jobs, d_vals_out, total_funcs, d_bumps + 5, d_ir_arena, d_meta, d_ir_to_byte,
            d_code_arena, d_bumps + 2, CODE_ARENA_CAP,
            d_reloc_arena, d_bumps + 3, RELOC_ARENA_CAP);
        if (enable_icf) {
            const TuEnv* d_pch_envs_ptr = use_pch ? (const TuEnv*)pch->d_pch_envs : nullptr;
            uint32_t icf_blocks = (total_funcs + 255u) / 256u;
            k_icf_scatter_code<<<icf_blocks, 256>>>(
                ts.d_src, d_envs, d_pch_envs_ptr, d_tu_pch_id, d_jobs, d_meta,
                d_icf_canon, d_icf_ok, d_reloc_arena, d_bumps + 3, RELOC_ARENA_CAP, total_funcs);
            k_icf_clear_dead_canons<<<icf_blocks, 256>>>(d_jobs, d_meta, total_funcs);
        }
    }
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_x86_lower_ms = fms;
    {
        uint32_t h_cr[2] = {0, 0};
        HIP_CHECK(hipMemcpy(h_cr, d_bumps + 2, sizeof(uint32_t) * 2, hipMemcpyDeviceToHost));
        if (h_cr[0] > CODE_ARENA_CAP)  return 1u << TBL_CODE;
        if (h_cr[1] > RELOC_ARENA_CAP) return 1u << TBL_RELOCS;
    }

    if (total_funcs > 0u) {
        uint32_t first = UINT32_MAX;
        uint32_t* d_first = d_bumps + 40;
        HIP_CHECK(hipMemcpy(d_first, &first, sizeof(first), hipMemcpyHostToDevice));
        k_find_failed_func<<<(total_funcs + 255u) / 256u, 256>>>(d_jobs, total_funcs, d_first);
        HIP_CHECK(hipMemcpy(&first, d_first, sizeof(first), hipMemcpyDeviceToHost));
        if (first != UINT32_MAX) {
            FailedFunc ff{}, *d_ff = nullptr;
            HIP_CHECK(hipMalloc(&d_ff, sizeof(ff)));
            k_describe_func<<<1, 1>>>(d_jobs, d_envs, ts.d_src, ts.d_off, first, d_ff);
            HIP_CHECK(hipMemcpy(&ff, d_ff, sizeof(ff), hipMemcpyDeviceToHost));
            hipFree(d_ff);
            if ((ff.error_code == ERR_TABLES || ff.error_code == -98) && scale.mul[TBL_FUNC] < TableScale::max_of(TBL_FUNC)) return 1u << TBL_FUNC;
            if (ff.error_code == ERR_NESTING && scale.mul[TBL_STACK] < TableScale::MAX_STACK) return 1u << TBL_STACK;
            out.error = std::string("could not compile function '") + ff.name + "' (" + std::to_string(ff.tokens) + " tokens): " +
                        error_text(ff.error_code);
            out.error_tu = ff.tu_id;
            out.error_off = ff.src_off;
            return 0u;
        }
    }

    // Fast 8-byte GPU check for files with asm: skips 945KB h_envs_post D2H on non-kernel builds!
    auto tm_t0 = std::chrono::high_resolution_clock::now();
    HIP_CHECK(hipMemsetAsync(d_bumps + 20, 0, sizeof(uint32_t) * 2));
    k_check_real_asm<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus, d_bumps + 20);
    uint32_t h_asm_cnts[2] = {0, 0};
    HIP_CHECK(hipMemcpy(h_asm_cnts, d_bumps + 20, sizeof(uint32_t) * 2, hipMemcpyDeviceToHost));

    std::vector<TuEnv> h_envs_post;
    std::vector<uint32_t> mini_tus;
    if (h_asm_cnts[0] > 0u) {
        h_envs_post.resize(num_tus);
        HIP_CHECK(hipMemcpy(h_envs_post.data(), d_envs, sizeof(TuEnv) * num_tus, hipMemcpyDeviceToHost));
        for (uint32_t t = 0; t < num_tus; t++) {
            if (h_envs_post[t].has_real_asm == 1u) mini_tus.push_back(t);
        }
    }

    // Compact Mini-GAS inputs ON GPU (one block of 256 threads per file)
    host_asm::MiniGasWavePack mini_pack;
    if (!mini_tus.empty()) {
        MiniTuCounts* d_mc = P.mini_cnts.ensure<MiniTuCounts>(num_tus);
        k_mini_gas_count<<<num_tus, 256>>>(
            ts.d_src, d_tus, d_envs, d_jobs, d_ir_arena, d_meta, num_tus, d_mc);
        std::vector<MiniTuCounts> h_mc(num_tus), h_mo(num_tus);
        HIP_CHECK(hipMemcpy(h_mc.data(), d_mc, sizeof(MiniTuCounts) * num_tus, hipMemcpyDeviceToHost));

        MiniTuCounts tot{0, 0, 0, 0, 0, 0};
        for (uint32_t t = 0; t < num_tus; t++) {
            h_mo[t] = tot;
            if (h_envs_post[t].has_real_asm == 1u && (h_mc[t].n_funcs > 0 || h_mc[t].n_top_asm_bytes > 0)) {
                mini_pack.tus.push_back(host_asm::MiniTuSlice{
                    t, h_envs_post[t].compile_flags,
                    tot.n_funcs, h_mc[t].n_funcs,
                    tot.n_aliases, h_mc[t].n_aliases,
                    tot.n_asm_bytes, h_mc[t].n_top_asm_bytes
                });
            }
            tot.n_funcs         += h_mc[t].n_funcs;
            tot.n_aliases       += h_mc[t].n_aliases;
            tot.n_ops           += h_mc[t].n_ops;
            tot.n_str_bytes     += h_mc[t].n_str_bytes;
            tot.n_asm_bytes     += h_mc[t].n_asm_bytes;
            tot.n_top_asm_bytes += h_mc[t].n_top_asm_bytes;
        }
        if (tot.n_funcs > 0 || tot.n_top_asm_bytes > 0) {
            MiniTuCounts* d_mo = P.mini_offs.ensure<MiniTuCounts>(num_tus);
            HIP_CHECK(hipMemcpyAsync(d_mo, h_mo.data(), sizeof(MiniTuCounts) * num_tus, hipMemcpyHostToDevice));
            auto* d_mf = P.mini_funcs.ensure<host_asm::MiniFuncDesc>(tot.n_funcs ? tot.n_funcs : 1u);
            auto* d_ma = P.mini_aliases.ensure<host_asm::MiniAliasDesc>(tot.n_aliases ? tot.n_aliases : 1u);
            auto* d_mp = P.mini_ops.ensure<IrOp>(tot.n_ops ? tot.n_ops : 1u);
            auto* d_ms = P.mini_strs.ensure<char>(tot.n_str_bytes ? tot.n_str_bytes : 1u);
            auto* d_mm = P.mini_asms.ensure<char>(tot.n_asm_bytes ? tot.n_asm_bytes : 1u);

            k_mini_gas_pack<<<num_tus, 256>>>(
                ts.d_src, d_tus, d_envs, d_jobs, d_ir_arena, d_meta, num_tus,
                d_mo, d_mf, d_ma, d_mp, d_ms, d_mm);

            mini_pack.funcs.resize(tot.n_funcs);
            mini_pack.aliases.resize(tot.n_aliases);
            mini_pack.ops.resize(tot.n_ops);
            mini_pack.strs.resize(tot.n_str_bytes);
            mini_pack.asms.resize(tot.n_asm_bytes);
            if (tot.n_funcs)     HIP_CHECK(hipMemcpyAsync(mini_pack.funcs.data(), d_mf, sizeof(host_asm::MiniFuncDesc) * tot.n_funcs, hipMemcpyDeviceToHost));
            if (tot.n_aliases)   HIP_CHECK(hipMemcpyAsync(mini_pack.aliases.data(), d_ma, sizeof(host_asm::MiniAliasDesc) * tot.n_aliases, hipMemcpyDeviceToHost));
            if (tot.n_ops)       HIP_CHECK(hipMemcpyAsync(mini_pack.ops.data(), d_mp, sizeof(IrOp) * tot.n_ops, hipMemcpyDeviceToHost));
            if (tot.n_str_bytes) HIP_CHECK(hipMemcpyAsync(mini_pack.strs.data(), d_ms, tot.n_str_bytes, hipMemcpyDeviceToHost));
            if (tot.n_asm_bytes) HIP_CHECK(hipMemcpyAsync(mini_pack.asms.data(), d_mm, tot.n_asm_bytes, hipMemcpyDeviceToHost));
            HIP_CHECK(hipStreamSynchronize(0));
        }
    }
    if (tr && !mini_tus.empty()) {
        double mpack_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tm_t0).count();
        fprintf(stderr, "[TRACE] MiniPack done (%.2fms mini=%zu)\n", mpack_ms, mini_tus.size());
        fflush(stderr);
    }

    // ========================================================
    // Kernel D4: Parallel GPU ELF64 `.o` Construction
    // ========================================================
    ElfOutputDesc* d_elf_out  = P.elf_out.ensure<ElfOutputDesc>(num_tus);
    uint32_t*      d_elf_szs  = P.elf_szs.ensure<uint32_t>(num_tus + 1);
    uint32_t*      d_elf_offs = P.elf_offs.ensure<uint32_t>(num_tus + 1);
    HIP_CHECK(hipMemsetAsync(d_elf_szs, 0, sizeof(uint32_t) * (num_tus + 1)));

    hipEvent_t ee_0, ee_1, ee_2, ee_3, ee_4;
    if (tr) {
        hipEventCreate(&ee_0); hipEventCreate(&ee_1); hipEventCreate(&ee_2);
        hipEventCreate(&ee_3); hipEventCreate(&ee_4);
    }
    HIP_CHECK(hipEventRecord(P.ev0));
    if (tr) HIP_CHECK(hipEventRecord(ee_0));
    k_elf_layout_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_jobs, total_funcs, ts.d_src, d_elf_out, d_elf_szs, true);
    if (tr) HIP_CHECK(hipEventRecord(ee_1));
    size_t tb_e = 0;
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(nullptr, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    d_tmp = P.prim_tmp.ensure<uint8_t>(tb_e + 16);
    HIP_CHECK(hipcub::DeviceScan::ExclusiveSum(d_tmp, tb_e, d_elf_szs, d_elf_offs, num_tus + 1));
    uint32_t total_elf_bytes = 0;
    HIP_CHECK(hipMemcpy(&total_elf_bytes, d_elf_offs + num_tus, sizeof(uint32_t), hipMemcpyDeviceToHost));
    uint8_t* d_elf_buf = P.elf_buf.ensure<uint8_t>(total_elf_bytes + 64);
    if (total_elf_bytes > 0u) HIP_CHECK(hipMemsetAsync(d_elf_buf, 0, total_elf_bytes));
    if (tr) HIP_CHECK(hipEventRecord(ee_2));
    k_elf_emit_tus<<<num_tus, 256>>>(d_tus, num_tus, d_envs, d_jobs, d_code_arena, d_reloc_arena,
                                     ts.d_src, d_elf_out, d_elf_offs, d_elf_buf, d_sym_map, MAX_SYMS_TU, 0u, true);
    if (tr) HIP_CHECK(hipEventRecord(ee_3));
    if (total_funcs > 0u) {
        uint32_t fg = (total_funcs + 3u) / 4u;
        if (fg > 65535u) fg = 65535u;
        k_elf_emit_funcs<<<fg, 128>>>(d_envs, d_jobs, total_funcs, d_code_arena, d_reloc_arena,
                                      d_elf_out, d_elf_buf, d_sym_map, MAX_SYMS_TU);
    }
    if (tr) HIP_CHECK(hipEventRecord(ee_4));
    HIP_CHECK(hipEventRecord(P.ev1));
    HIP_CHECK(hipEventSynchronize(P.ev1));
    HIP_CHECK(hipEventElapsedTime(&fms, P.ev0, P.ev1));
    prof.gpu_elf_build_ms = fms;
    if (tr) {
        float e1=0, e2=0, e3=0, e4=0;
        hipEventElapsedTime(&e1, ee_0, ee_1);
        hipEventElapsedTime(&e2, ee_1, ee_2);
        hipEventElapsedTime(&e3, ee_2, ee_3);
        hipEventElapsedTime(&e4, ee_3, ee_4);
        fprintf(stderr, "[TRACE] ELF done (%.2fms [layout=%.2f scan+zero=%.2f emitMeta=%.2f emitFuncs=%.2f] elf_bytes=%.2fMB)\n",
                fms, e1, e2, e3, e4, total_elf_bytes / (1024.0 * 1024.0));
        fflush(stderr);
        hipEventDestroy(ee_0); hipEventDestroy(ee_1); hipEventDestroy(ee_2);
        hipEventDestroy(ee_3); hipEventDestroy(ee_4);
    }

    // Fast D2H (joins background hipHostMalloc if overlapped with GPU kernels)
    auto td0 = std::chrono::high_resolution_clock::now();
    if (out.ensure_pinned_ready) out.ensure_pinned_ready(out.pinned_buf, out.pinned_cap);
    std::vector<ElfOutputDesc> h_elf_out(num_tus);
    out.tu_off.resize(num_tus);
    out.tu_size.resize(num_tus);
    out.tu_text_size.resize(num_tus);
    out.total_bytes = total_elf_bytes;
    HIP_CHECK(hipMemcpy(h_elf_out.data(), d_elf_out, sizeof(ElfOutputDesc) * num_tus, hipMemcpyDeviceToHost));
    bool used_pinned = (out.pinned_buf && total_elf_bytes > 0 && total_elf_bytes <= out.pinned_cap);
    if (total_elf_bytes > 0) {
        if (used_pinned) {
            HIP_CHECK(hipMemcpy(out.pinned_buf, d_elf_buf, total_elf_bytes, hipMemcpyDeviceToHost));
        } else {
            out.elf_buf.resize(total_elf_bytes);
            HIP_CHECK(hipMemcpy(out.elf_buf.data(), d_elf_buf, total_elf_bytes, hipMemcpyDeviceToHost));
        }
    }
    auto td1 = std::chrono::high_resolution_clock::now();
    prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    uint64_t code_sum = 0;
    for (uint32_t i = 0; i < num_tus; i++) {
        out.tu_off[i] = h_elf_out[i].out_off;
        out.tu_size[i] = h_elf_out[i].out_size;
        out.tu_text_size[i] = h_elf_out[i].text_size;
        code_sum += h_elf_out[i].text_size;
    }

    // Files with asm still need the functions that contain it: host threads assemble those and merge them
    // with the object from the GPU while the next wave runs.
    if (!mini_pack.tus.empty()) {
        struct WaveFinalizeState {
            uint32_t num_tus;
            const uint8_t* pinned_ptr = nullptr;
            std::vector<uint8_t> owned_elf_buf;
            std::vector<uint32_t> tu_off;
            std::vector<uint32_t> tu_size;
            std::vector<uint8_t> has_asm;
            host_asm::MiniGasWavePack mini_pack;
        };
        auto st = std::make_shared<WaveFinalizeState>();
        st->num_tus = num_tus;
        if (used_pinned) st->pinned_ptr = out.pinned_buf;
        else st->owned_elf_buf = std::move(out.elf_buf);
        st->tu_off  = out.tu_off;
        st->tu_size = out.tu_size;
        st->has_asm.assign(num_tus, 0);
        for (const auto& sl : mini_pack.tus) st->has_asm[sl.tu_id] = 1;
        st->mini_pack = std::move(mini_pack);

        out.async_finalize_and_write = [st](const OutputSink& sink, bool append_archive) -> bool {
            const uint8_t* base_elf = st->pinned_ptr ? st->pinned_ptr : st->owned_elf_buf.data();
            const bool to_archive = !sink.archive_path.empty();

            std::vector<std::vector<uint8_t>> arch_owned;
            std::vector<const uint8_t*> arch_ptrs;
            std::vector<size_t> arch_sizes;
            if (to_archive) {
                arch_owned.resize(st->num_tus);
                arch_ptrs.resize(st->num_tus, nullptr);
                arch_sizes.resize(st->num_tus, 0);
            }

            auto emit_tu_bytes = [&](uint32_t t, const uint8_t* data, size_t sz, std::vector<uint8_t>* owned_move = nullptr) -> bool {
                if (to_archive) {
                    if (owned_move) {
                        arch_owned[t] = std::move(*owned_move);
                        arch_ptrs[t] = arch_owned[t].data();
                        arch_sizes[t] = arch_owned[t].size();
                    } else {
                        arch_ptrs[t] = data;
                        arch_sizes[t] = sz;
                    }
                    return true;
                }
                int fd = (sink.dir_fd >= 0 && t < sink.rel_names.size())
                             ? ::openat(sink.dir_fd, sink.rel_names[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644)
                             : ::open(sink.paths[t].c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (fd < 0) return false;
                size_t done = 0;
                while (done < sz) {
                    ssize_t w = ::write(fd, data + done, sz - done);
                    if (w <= 0) { ::close(fd); return false; }
                    done += (size_t)w;
                }
                ::close(fd);
                return true;
            };

            // The files with the most asm first, so that no thread is left with a big one at the end
            const bool do_trace = (getenv("HIP_CC_TRACE") != nullptr);
            auto tg_t0 = std::chrono::high_resolution_clock::now();
            size_t n_mini = st->mini_pack.tus.size();
            std::vector<size_t> mini_order(n_mini);
            for (size_t i = 0; i < n_mini; i++) mini_order[i] = i;
            std::sort(mini_order.begin(), mini_order.end(), [&](size_t a, size_t b) {
                const auto& sa = st->mini_pack.tus[a];
                const auto& sb = st->mini_pack.tus[b];
                uint64_t wa = (sa.top_asm_len > 0 ? 1000000ULL + (uint64_t)sa.top_asm_len : 0ULL) + (uint64_t)sa.func_cnt * 16ULL;
                uint64_t wb = (sb.top_asm_len > 0 ? 1000000ULL + (uint64_t)sb.top_asm_len : 0ULL) + (uint64_t)sb.func_cnt * 16ULL;
                return wa > wb;
            });

            std::vector<uint32_t> pure_tus;
            pure_tus.reserve(st->num_tus);
            for (uint32_t t = 0; t < st->num_tus; t++) {
                if (!st->has_asm[t]) pure_tus.push_back(t);
            }
            size_t n_pure = pure_tus.size();
            size_t total_jobs = n_mini + n_pure;
            auto tg_t1 = std::chrono::high_resolution_clock::now();

            std::atomic<bool> ok{true};
            std::atomic<size_t> stat_fns{0};
            std::atomic<uint64_t> max_us{0};
            std::mutex msg_lock;
            if (total_jobs > 0) {
                std::atomic<size_t> next_idx{0};
                unsigned nthr = std::thread::hardware_concurrency();
                if (nthr < 4) nthr = 4;
                unsigned max_thr = to_archive ? 28u : 20u;
                if (nthr > max_thr) nthr = max_thr;
                if (nthr > total_jobs) nthr = (unsigned)total_jobs;
                std::vector<std::thread> workers;
                workers.reserve(nthr);
                for (unsigned th = 0; th < nthr; th++) {
                    workers.emplace_back([&]() {
                        std::vector<uint8_t> asm_obj, merged_obj;
                        while (true) {
                            size_t idx = next_idx.fetch_add(1);
                            if (idx >= total_jobs) break;
                            if (idx < n_mini) {
                                auto tj0 = do_trace ? std::chrono::high_resolution_clock::now() : std::chrono::high_resolution_clock::time_point{};
                                const auto& sl = st->mini_pack.tus[mini_order[idx]];
                                if (do_trace) stat_fns.fetch_add(sl.func_cnt, std::memory_order_relaxed);
                                asm_obj.clear();
                                merged_obj.clear();
                                host_elf::AsmSymbols syms;
                                std::string error;
                                bool good = host_asm::assemble_tu(st->mini_pack, sl, asm_obj, syms, error);
                                if (good && !host_elf::merge_elf64_objs(base_elf + st->tu_off[sl.tu_id], st->tu_size[sl.tu_id], asm_obj.data(), asm_obj.size(), merged_obj, syms)) {
                                    good = false;
                                    error = "asm: " + (syms.error.empty() ? "its object can't be merged" : syms.error);
                                }
                                if (!good || !syms.warnings.empty()) {
                                    const std::string obj = sl.tu_id < sink.rel_names.size() ? sink.rel_names[sl.tu_id] : sl.tu_id < sink.paths.size() ? sink.paths[sl.tu_id] : std::string("?");
                                    std::lock_guard<std::mutex> g(msg_lock);
                                    for (const auto& w : syms.warnings) fprintf(stderr, "hip-cc: warning: %s: %s\n", obj.c_str(), w.c_str());
                                    if (!good) fprintf(stderr, "hip-cc: error: %s: %s\n", obj.c_str(), error.c_str());
                                }
                                if (!good) { ok = false; continue; }
                                if (!emit_tu_bytes(sl.tu_id, merged_obj.data(), merged_obj.size(), &merged_obj)) ok = false;
                                if (do_trace) {
                                    uint64_t us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                                                      std::chrono::high_resolution_clock::now() - tj0).count();
                                    uint64_t prev = max_us.load(std::memory_order_relaxed);
                                    while (us > prev && !max_us.compare_exchange_weak(prev, us, std::memory_order_relaxed)) {}
                                }
                            } else {
                                uint32_t t = pure_tus[idx - n_mini];
                                if (!emit_tu_bytes(t, base_elf + st->tu_off[t], st->tu_size[t])) ok = false;
                            }
                        }
                    });
                }
                for (auto& w : workers) w.join();
            }
            if (!ok.load()) return false;
            auto tg_t2 = std::chrono::high_resolution_clock::now();
            bool ret = true;
            if (to_archive) {
                ret = write_gnu_ar_archive(sink.archive_path, sink.rel_names, arch_ptrs, arch_sizes, append_archive);
            }
            if (do_trace) {
                auto tg_t3 = std::chrono::high_resolution_clock::now();
                double cls_ms = std::chrono::duration<double, std::milli>(tg_t1 - tg_t0).count();
                double wrk_ms = std::chrono::duration<double, std::milli>(tg_t2 - tg_t1).count();
                double ar_ms  = std::chrono::duration<double, std::milli>(tg_t3 - tg_t2).count();
                fprintf(stderr, "[TRACE-ASM] wave tus=%u without=%zu with=%zu funcs=%zu\n", st->num_tus, n_pure, n_mini, stat_fns.load());
                fprintf(stderr, "[TRACE-ASM-TIME] sort=%.2fms workers=%.2fms (longest file %.2fms) ar=%.2fms\n", cls_ms, wrk_ms, max_us.load() / 1000.0, ar_ms);
                fflush(stderr);
            }
            return ret;
        };
    }
    prof.total_code_bytes = code_sum;
    sizes.keep(kind, num_tus, scale);
    return 0u;
}

void gpu_run_backend(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags,
    const GpuPchContext* pch,
    const int8_t* d_tu_pch_id)
{
    TableScale scale;
    bool first = true;
    while (uint32_t full = run_backend_once(ts, d_tus, num_tus, prof, out, compile_flags, pch, d_tu_pch_id, scale, first)) {
        first = false;
        if (const char* t = scale.grow(full)) {
            out.error = std::string("too many ") + t;
            break;
        }
        scale.trace("batch", full);
        if (full & (1u << TBL_STACK)) HIP_CHECK(hipDeviceSetLimit(hipLimitStackSize, GPU_STACK_BYTES * scale.mul[TBL_STACK]));
    }
    if (scale.mul[TBL_STACK] > 1u) HIP_CHECK(hipDeviceSetLimit(hipLimitStackSize, GPU_STACK_BYTES));
}
