#pragma once
#include "gpu_x86_enc.hpp"
#include "gpu_types.hpp"
#include "gpu_decl_pass.hpp"
#include "gpu_func_codegen.hpp"
#include "gpu_ir.hpp"

// The kernel that turns functions into IR. backend_parse_c99.hip and backend_parse_kernel.hip each compile
// one variant, which takes as long as the rest of the backend.
// IR reserved for one function, at 6 ops per token. The arena is sized from the
// same estimate, so this only bounds a single function.
static constexpr uint32_t MAX_FUNC_IR = 4u * 1024u * 1024u;

template <bool ENABLE_ASM, bool KERNEL_MODEL>
__global__ __launch_bounds__(64, 10) void k_parse_to_ir(
    TokenStreamSoA ts,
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
    ForkQueue forks,
    const uint32_t* __restrict__ d_skip,  // jobs that are not UINT32_MAX here are copies of another one
    const uint32_t* __restrict__ d_again, // not null: only compiles these jobs, each by one worker
    uint32_t n_again,
    DeferredLocalStaticInit* __restrict__ d_def_static,
    uint32_t* __restrict__ d_def_static_cnt,
    uint32_t table_mul,
    ParseTraceRec* __restrict__ d_trace)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t w_in_blk = threadIdx.x >> 5;
    uint32_t warps_per_blk = (blockDim.x >= 64u) ? (blockDim.x >> 5) : 1u;
    uint32_t wid = blockIdx.x * warps_per_blk + w_in_blk;
    // SMEM-resident hot parser state (~5.0 KB/block -> 50 KB at 10 blks/SM)
    // Eliminates 32-lane interleaved local-memory L1D thrashing for FuncCompilerT, local_hash[256], sym_cache[32], and field_cache[16]!
    __shared__ alignas(16) uint8_t s_fc_raw[2][sizeof(FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>)];
    __shared__ int16_t         s_local_hash[2][256];
    __shared__ SymCacheEntry   s_sym_cache[2][32];
    __shared__ FieldCacheEntry s_field_cache[2][16];
    // 32-lane warp-parallel ONCE-per-worker init (~8 cycles in SMEM + ~8 cycles in VRAM!)
    FuncScratch* my_sc = FuncScratch::at(d_scratches, wid, table_mul);
    for (uint32_t i = lane; i < 256u; i += 32u) {
        s_local_hash[w_in_blk][i] = -1;
        my_sc->const_memo[i].epoch = 0u;
    }
    s_sym_cache[w_in_blk][lane].epoch = 0u;
    if (lane < 16u) s_field_cache[w_in_blk][lane].pad = 0u;
    if (lane == 0u) {
        my_sc->memo_epoch  = 1u;
        my_sc->cache_epoch = 1u;
        my_sc->bind(table_mul);
        my_sc->dscr.init();
    }
    __syncwarp();
    if (lane != 0u) return;
    FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>& fc =
        *reinterpret_cast<FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>*>(s_fc_raw[w_in_blk]);
    FuncProf& local_prof = my_sc->prof_buf;

    // How much room a function needs is only known afterwards, and the estimate is ten times too much for most. So a worker takes
    // pieces of the arena that are large enough for several, and puts them there one after the other.
    constexpr uint32_t PIECE = 8192u;
    uint32_t room_at = 0u, room_left = 0u;
    auto take_room = [&](uint32_t n, uint32_t& off) {
        if (n > room_left) {
            const uint32_t size = n > PIECE ? n : PIECE, at = atomicAdd(d_ir_bump, size);
            if (at + size > ir_arena_cap) return false;
            room_at = at; room_left = size;
        }
        off = room_at;
        return true;
    };
    auto keep_room = [&](uint32_t used) { room_at += used; room_left -= used; };

    // Everything but what belongs to one function
    auto start = [&](uint32_t jid, uint32_t tok_s, uint32_t tok_e, uint32_t ir_off, uint32_t ir_cap, bool may_fork) {
        my_sc->dscr.field_sp = 0;
        my_sc->dscr.param_sp = 0;
        my_sc->if_jmp_sp     = 0;
        const FuncJob& fj = d_jobs[jid];
        fc = {};
        fc.cur = {&ts, tok_s, tok_e, &my_sc->dscr};
        fc.wave_ts = &ts;
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_ir_arena + ir_off, 0, ir_cap, 0, false};
        fc.sc  = my_sc;
        fc.local_hash_ptr   = s_local_hash[w_in_blk];
        fc.sym_cache_ptr    = s_sym_cache[w_in_blk];
        fc.sym_cache_mask   = 31u;
        fc.field_cache_ptr  = s_field_cache[w_in_blk];
        fc.field_cache_mask = 15u;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.tu_id        = fj.tu_id;
        fc.prof         = d_trace ? &local_prof : nullptr;
        fc.d_def_static     = d_def_static;
        fc.d_def_static_cnt = d_def_static_cnt;
        fc.job = jid;
        if (may_fork) fc.forks = forks;
    };
    auto note_time = [&](uint64_t t0, const FuncJob& fj, uint32_t tok_s, uint32_t tokens, uint32_t ir_len) {
        const uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
        if (kclk > atomicMax(&d_trace->max_kclk, kclk)) {
            d_trace->tu_id = fj.tu_id;
            d_trace->tok_len = tokens;
            d_trace->ir_len = ir_len;
            d_trace->sym_id = fj.sym_id;
            d_trace->tok_s = tok_s;
            d_trace->prof = local_prof;
        }
    };

    auto run_function = [&](uint32_t jid, bool may_fork) {
        uint64_t t0 = d_trace ? clock64() : 0ULL;
        if (d_trace) local_prof = {};
        FuncJob& fj = d_jobs[jid];
        may_fork = may_fork && fj.tok_len >= forks.function;

        // Grows with the tables if the code does not fit. Without its tasks, a function needs less.
        uint32_t est_ir = ((may_fork ? fj.tok_len * 3u / 2u : fj.tok_len * 6u) + 1536u) * table_mul;
        if (est_ir > MAX_FUNC_IR) est_ir = MAX_FUNC_IR;
        uint32_t ir_off = 0u;
        if (!take_room(est_ir, ir_off)) {
            fj.error_code = -99;
            d_meta[jid] = {0, 0, 0, 0};
            return;
        }
        start(jid, fj.body_start, fj.body_end + 1u, ir_off, est_ir, may_fork);
        fc.compile_function();

        uint32_t actual_ir = (fc.a.pos <= est_ir) ? fc.a.pos : est_ir;
        keep_room(actual_ir);
        d_meta[jid] = {ir_off, actual_ir, 0, 0};
        fj.error_code = fc.a.overflow ? -98 : fc.err_code;
        if (tu_was_too_deep(*fc.env, true)) fj.error_code = ERR_NESTING;
        if (fj.error_code != 0) fj.code_off = fc.err_pos; // there is no code; see k_describe_func()
        if (fc.fork_root != FORK_NONE) {
            ForkRoot& root = forks.roots[fc.fork_root];
            root.code.ir_off = ir_off;
            if (fj.error_code != 0) root.code.status = FORK_FAILED;
            if (d_trace) { root.began = (uint32_t)(t0 >> 10); root.ended = (uint32_t)(clock64() >> 10); }
        }
        if (d_trace) note_time(t0, fj, UINT32_MAX, fj.tok_len, actual_ir);
    };
    auto run_task = [&](uint32_t no) {
        uint64_t t0 = d_trace ? clock64() : 0ULL;
        if (d_trace) local_prof = {};
        ForkTask& t = forks.tasks[no];
        while (*((volatile uint32_t*)&t.ready) == 0u) {}
        __threadfence(); // pairs with the one in fork(). This core may have read next to the types and variables that were added there, and would go on seeing what was there before.
        if (t.kind == FORK_CASES || t.kind == FORK_DEFAULT) { t.code.status = FORK_DONE; return; }
        const uint32_t jid = forks.roots[t.root].jid;
        const FuncJob& fj = d_jobs[jid];
        const uint32_t tokens = t.tok_e - t.tok_s;
        uint32_t est_ir = (tokens * 3u + 256u) * table_mul;
        if (est_ir > MAX_FUNC_IR) est_ir = MAX_FUNC_IR;
        uint32_t ir_off = 0u;
        if (!take_room(est_ir, ir_off)) { t.code.status = FORK_FAILED; return; }
        t.code.ir_off = ir_off;
        start(jid, t.tok_s, t.tok_e, ir_off, est_ir, true);
        fc.compile_task(no);
        keep_room(fc.a.pos <= est_ir ? fc.a.pos : est_ir);
        if (d_trace) { t.began = (uint32_t)(t0 >> 10); t.ended = (uint32_t)(clock64() >> 10); note_time(t0, fj, t.tok_s, tokens, fc.a.pos); }
    };

    if (d_again) {
        while (true) {
            const uint32_t i = atomicAdd(d_next_job, 1u);
            if (i >= n_again) return;
            run_function(d_again[i], false);
        }
    }

    // Tasks first: the largest functions begin first, and the end of everything waits for their parts.
    volatile uint32_t* const ctl = forks.ctl;
    while (true) {
        const uint32_t busy = ctl[FQ_BUSY], made = ctl[FQ_TASKS], there = made < forks.max_tasks ? made : forks.max_tasks, taken = ctl[FQ_TAKEN];
        const bool jobs = *((volatile uint32_t*)d_next_job) < num_jobs;
        if (taken >= there && !jobs) {
            if (busy == 0u) return; // whoever takes something right now also stays for the tasks that it makes
            __nanosleep(1024u);
            continue;
        }
        atomicAdd(forks.ctl + FQ_BUSY, 1u);
        if (taken < there) {
            if (atomicCAS(forks.ctl + FQ_TAKEN, taken, taken + 1u) == taken) run_task(taken);
        } else {
            const uint32_t slot = atomicAdd(d_next_job, 1u);
            if (slot < num_jobs) {
                const uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
                if (!d_skip || d_skip[jid] == UINT32_MAX) run_function(jid, forks.tasks != nullptr);
            }
        }
        __threadfence(); // the tasks that were made are there before nobody is busy
        atomicSub(forks.ctl + FQ_BUSY, 1u);
    }
}
