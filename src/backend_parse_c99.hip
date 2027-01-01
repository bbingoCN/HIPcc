#include "gpu_parse_kernel.hpp"

template __global__ void k_parse_to_ir<false, false>(TokenStreamSoA, TokenStreamSoA, TuEnv* __restrict__, FuncJob* __restrict__, const uint32_t* __restrict__, uint32_t, uint32_t* __restrict__, FuncScratch* __restrict__, IrOp* __restrict__, uint32_t* __restrict__, uint32_t, IrFuncMeta* __restrict__, ForkQueue, const uint32_t* __restrict__, const uint32_t* __restrict__, uint32_t, DeferredLocalStaticInit* __restrict__, uint32_t* __restrict__, uint32_t, ParseTraceRec* __restrict__);
