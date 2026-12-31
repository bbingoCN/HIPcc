#pragma once
#include <functional>
#include "gpu_x86_enc.hpp"
#include "gpu_types.hpp"
#include "gpu_decl_pass.hpp"
#include "gpu_ir.hpp"

struct IrInfo;
// The optimizer for -O1, see gpu_ir_flat.hpp. All pointers are to memory of the GPU.
struct FlatOptimize {
    const char* d_src; FuncJob* d_jobs; const TuEnv* d_envs; const TuEnv* d_pch_envs; const int8_t* d_tu_pch_id;
    uint32_t total_funcs;
    uint32_t* d_order; const uint32_t* d_keys; // the functions by level, and the level from bit 24 on
    const uint32_t* d_edges; uint32_t num_edges; // pairs of a function and one that it can copy
    IrOp* d_ir_arena; uint32_t* d_ir_bump; uint32_t ir_arena_cap;
    IrFuncMeta* d_meta; const uint32_t* d_icf_canon; uint8_t* d_icf_ok; IrInfo* d_info;
    std::function<uint8_t*(size_t)> scratch; // gives memory of that size
    uint32_t groups;
    bool copy_calls, trace;
};
bool ir_optimize_flat(const FlatOptimize& o); // false: d_ir_arena is too small
void ir_optimize_flat_release();              // gives back the memory that it keeps
