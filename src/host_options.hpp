#pragma once
// Which of GCC's -f and -m options hip-cc knows but has nothing to do for, or doesn't support.
#include <cstring>
#include <string>

enum class OptionKind {
    HARMLESS,    // about speed, messages or something that hip-cc does anyway
    UNPROTECTED, // asks for a protection, or another extra, that is missing: the program still works, so it's a warning
    UNSUPPORTED, // the program would not do what it should
    UNKNOWN,
};

// `a` is a whole argument that starts with -f or -m, and that hip-cc has no own rule for.
inline OptionKind classify_option(const std::string& a) {
    auto starts = [](const char* s, const char* pre) { return strncmp(s, pre, strlen(pre)) == 0; };
    auto listed = [](const std::string& n, const char* const* l) { for (; *l; l++) if (n == *l) return true; return false; };
    const bool f = a[1] == 'f';
    const bool no = a.compare(2, 3, "no-") == 0;
    const std::string name = a.substr(no ? 5 : 2, a.find('=') == std::string::npos ? std::string::npos : a.find('=') - (no ? 5 : 2));
    const std::string value = a.find('=') == std::string::npos ? "" : a.substr(a.find('=') + 1);
    const char* n = name.c_str();

    static const char* const unprotected[] = {
        "stack-protector", "stack-protector-strong", "stack-protector-all", "stack-protector-explicit", "stack-clash-protection", "stack-check",
        "cf-protection", "hardened", "trivial-auto-var-init", "zero-init-padding-bits", "zero-call-used-regs", "strub",
        "harden-compares", "harden-conditional-branches", "harden-control-flow-redundancy",
        "callgraph-info", "stack-usage", "stack-limit-register", "stack-limit-symbol",
        "profile-arcs", "test-coverage", "profile-generate", "profile-use", "auto-profile", "lto", "whole-program",
        "common", // the linker then says which variables are defined twice
        nullptr};
    static const char* const unsupported[] = {
        "pack-struct", "short-enums", "leading-underscore", "instrument-functions", "patchable-function-entry", "trapv", "split-stack",
        "non-call-exceptions", "call-saved-reg", "wide-exec-charset", "exec-charset", "input-charset", "openmp", "openacc",
        "tm", "cilkplus", "syntax-only", "plugin", nullptr};
    static const char* const harmless[] = {
        "aggressive-loop-optimizations", "allow-store-data-races", "asm", "associative-math", "asynchronous-unwind-tables", "auto-inc-dec",
        "bit-tests", "branch-count-reg", "branch-probabilities", "builtin", "caller-saves", "code-hoisting", "combine-stack-adjustments",
        "compare-elim", "cond-mismatch", "conserve-stack", "cprop-registers", "crossjumping", "cse-follow-jumps", "cx-fortran-rules",
        "cx-limited-range", "data-sections", "dce", "defer-pop", "delayed-branch", "delete-null-pointer-checks", "devirtualize",
        "directives-only", "dollars-in-identifiers", "dse", "early-inlining", "emit-class-debug-always", "exceptions", "excess-precision",
        "expensive-optimizations", "extended-identifiers", "fast-math", "fat-lto-objects", "finite-loops", "finite-math-only", "float-store", "fold-mem-offsets",
        "forward-propagate", "fp-contract", "fp-int-builtin-inexact", "function-cse", "function-sections", "gnu89-inline", "gnu-tm",
        "gnu-unique", "gcse", "graphite", "graphite-identity", "guess-branch-probability", "hoist-adjacent-loads", "ident",
        "implicit-constexpr", "indirect-inlining", "isolate-erroneous-paths-dereference", "ivopts", "jump-tables", "keep-inline-functions",
        "keep-static-consts", "keep-static-functions", "large-source-files", "late-combine-instructions", "lifetime-dse", "live-range-shrinkage",
        "lra-remat", "math-errno", "max-errors", "merge-all-constants", "merge-constants", "message-length", "min-function-alignment",
        "modulo-sched", "move-loop-invariants", "ms-extensions", "omit-frame-pointer", "optimize-sibling-calls", "optimize-strlen",
        "partial-inlining", "peel-loops", "peephole", "peephole2", "plan9-extensions", "plt", "predictive-commoning", "printf-return-value",
        "profile-partial-training", "random-seed", "reciprocal-math", "ree", "rename-registers", "rerun-cse-after-loop", "rounding-math",
        "rtti", "save-optimization-record", "schedule-insns", "schedule-insns2", "section-anchors", "semantic-interposition", "show-column",
        "shrink-wrap", "shrink-wrap-separate", "signaling-nans", "signed-bitfields", "signed-zeros", "single-precision-constant",
        "ssa-phiopt", "stdarg-opt", "store-merging", "strict-aliasing", "strict-flex-arrays", "strict-overflow", "strict-volatile-bitfields",
        "sync-libcalls", "tabstop", "thread-jumps", "threadsafe-statics", "toplevel-reorder", "tracer", "track-macro-expansion", "trapping-math",
        "tree-vectorize", "unit-at-a-time", "unreachable-traps", "unsafe-math-optimizations", "unswitch-loops", "unwind-tables", "var-tracking",
        "var-tracking-assignments", "variable-expansion-in-unroller", "vect-cost-model", "simd-cost-model", "verbose-asm", "version-loops-for-strides",
        "visibility", "vpt", "web", "working-directory", "wrapv", "wrapv-pointer", "zero-initialized-in-bss", "zero-link", "inline", "canonical-system-headers",
        "compare-debug", "eliminate-unused-debug-symbols", "eliminate-unused-debug-types", "use-linker-plugin", "use-ld", nullptr};
    static const char* const harmless_groups[] = {
        "align-", "builtin-", "debug-", "diagnostics-", "dump-", "gcse-", "if-conversion", "inline-", "ipa-", "ira-", "loop-", "lto-", "opt-info",
        "prefetch-loop-", "reorder-", "reschedule-", "sched-", "sched2-", "sel-sched-", "selective-scheduling", "split-", "tree-", "unroll-", "unconstrained-", nullptr};

    if (f) {
        if (starts(n, "sanitize")) return no ? OptionKind::HARMLESS : OptionKind::UNSUPPORTED;
        if (name == "cf-protection" && value == "none") return OptionKind::HARMLESS;
        if (listed(name, unprotected)) return no ? OptionKind::HARMLESS : OptionKind::UNPROTECTED;
        if (listed(name, unsupported)) return no ? OptionKind::HARMLESS : OptionKind::UNSUPPORTED;
        if (listed(name, harmless)) return OptionKind::HARMLESS;
        for (const char* const* g = harmless_groups; *g; g++) if (starts(n, *g)) return OptionKind::HARMLESS;
        return OptionKind::UNKNOWN;
    }

    static const char* const m_unsupported[] = {
        "32", "16", "x32", "iamcu", "fentry", "regparm", "rtd", "align-double", "96bit-long-double", "128bit-long-double", "long-double-64",
        "long-double-128", "ms-bitfields", "abi", "nop-mcount", "record-mcount", "cmodel", "fentry-name", "fentry-section", "sseregparm",
        "soft-float", "tls-direct-seg-refs", "incoming-stack-boundary", "stackrealign", nullptr};
    static const char* const m_harmless[] = {
        "64", "arch", "tune", "cpu", "tune-ctrl", "red-zone", "skip-rax-setup", "fp-ret-in-387", "80387", "hard-float", "fpmath", "fancy-math-387", "ieee-fp",
        "preferred-stack-boundary", "general-regs-only", "indirect-branch-register", "indirect-branch-cs-prefix", "stack-protector-guard",
        "stack-protector-guard-reg", "stack-protector-guard-offset", "stack-protector-guard-symbol", "omit-leaf-frame-pointer",
        "accumulate-outgoing-args", "push-args", "tls-dialect", "long-double-80", "direct-extern-access", "inline-all-stringops",
        "inline-stringops-dynamically", "stringop-strategy", "memcpy-strategy", "memset-strategy", "branch-cost", "large-data-threshold", "vzeroupper", "prefer-vector-width",
        "needed", "mitigate-rop", "relax-cmpxchg-loop", "partial-vector-fp-math", "avoid-indexed-addresses", "recip", "veclibabi", "asm",
        "mmx", "3dnow", "3dnowa", "fma", "fma4", "xop", "lwp", "f16c", "fsgsbase", "rdrnd", "rdseed", "adx", "aes", "vaes", "pclmul", "vpclmulqdq", "sha", "sha512", "sm3", "sm4",
        "popcnt", "abm", "lzcnt", "bmi", "bmi2", "tbm", "gfni", "movbe", "movdiri", "movdir64b", "cx16", "sahf", "crc32", "fxsr", "xsave", "xsaveopt", "xsavec", "xsaves",
        "prfchw", "clflushopt", "clwb", "clzero", "mwait", "mwaitx", "pku", "rdpid", "rtm", "hle", "shstk", "waitpkg", "wbnoinvd", "serialize", "tsxldtrk", "uintr", "kl", "widekl",
        "enqcmd", "cldemote", "ptwrite", "sgx", "pconfig", "hreset", "raoint", "cmpccxadd", "prefetchi", "evex512", "apxf", "usermsr", nullptr};
    if (name == "indirect-branch" || name == "function-return") return value == "keep" ? OptionKind::HARMLESS : OptionKind::UNPROTECTED;
    if (name == "harden-sls") return value == "none" ? OptionKind::HARMLESS : OptionKind::UNPROTECTED;
    if (name == "cmodel") return value == "small" ? OptionKind::HARMLESS : OptionKind::UNSUPPORTED;
    if (name == "abi") return value == "sysv" ? OptionKind::HARMLESS : OptionKind::UNSUPPORTED;
    if (name == "128bit-long-double" || name == "tls-direct-seg-refs") return no ? OptionKind::UNSUPPORTED : OptionKind::HARMLESS;
    if (listed(name, m_unsupported)) return no ? OptionKind::HARMLESS : OptionKind::UNSUPPORTED;
    if (listed(name, m_harmless) || starts(n, "sse") || starts(n, "ssse") || starts(n, "avx") || starts(n, "amx")) return OptionKind::HARMLESS;
    return OptionKind::UNKNOWN;
}
