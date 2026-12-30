#pragma once
// Device half of the linker. Every kernel starts one thread per item (file, symbol,
// section, relocation, ...). Threads only cooperate through atomics inside a kernel;
// anything one thread computes for another is read in a later kernel, because GPU
// caches are only made coherent at kernel boundaries.
#include "gpu_linker_prims.hpp"
#include <cuda_runtime.h>
#include <elf.h>
#include <stdint.h>

typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64; typedef int32_t i32; typedef int64_t i64;
static constexpr u32 NONE = 0xffffffffu;
static constexpr u32 LK_BLOCK = 256;
static constexpr u32 OS_SLOTS = 4096;   // hash slots for output section names
static constexpr u32 PRIO_BITS = 17;    // .init_array priorities 0..65535, and 65536 for "none"
static constexpr u32 LK_MAX_ERR = 256;
static constexpr u32 GOT_RESERVED = 3;  // the psABI reserves the first three words
static constexpr u32 COPY_CHUNK = 4096;
static constexpr u32 MERGE_CHUNK = 256;

struct LFile {
    u32 off, size;             // bytes in the blob; for a library, unused
    u32 is_dso, lazy, as_needed;
    u32 shoff, shnum, shstr, shstrsz; // absolute blob offset of the section headers and their strings
    u32 symoff, nsym, nlocal;  // symbol table: blob offset, entries, index of the first global
    u32 stroff, strsz;
    u32 shndxoff;              // SHT_SYMTAB_SHNDX, or 0
    u32 closed;                // library whose own dependencies are all part of this link
    u32 versym, verbase, nver; // library: version index per symbol; versions' names in ver_str
    u32 gbase;                 // first global in the array of all input globals
    u32 sbase, lbase;          // first section / local symbol, for files that are linked
};

struct GSec {
    u32 file, shndx, off, type;
    u64 size;
    u32 flags, align, entsize;
    u32 osec;                  // name slot first, then output section
    u32 rela_off, nrel;
    u32 live;                  // is copied to the output
    u32 merge;                 // index of a merged section or of an .eh_frame section, or NONE
    u64 out_off;               // offset inside the output section
};

struct LErr { u32 code, file, sec, sid; u64 a, b; };
enum LErrCode : u32 {
    LE_NONE, LE_NOT_X86, LE_NOT_REL, LE_DAMAGED, LE_REL_SECTION, LE_TWO_RELA, LE_SECTION_TYPE, LE_COMPRESSED_ALLOC, LE_LTO,
    LE_MULTIPLE, LE_HASH, LE_RELOC_TYPE, LE_NEED_PIC, LE_OVERFLOW, LE_DISCARDED, LE_TLS_MISMATCH, LE_TLS_IMPORT, LE_TLS_CODE,
    LE_COPY_SIZE, LE_PROTECTED, LE_WX, LE_EH_FRAME, LE_OSEC_NAMES, LE_WEAK_PIE, LE_TOO_BIG, LE_DSO_UNDEFINED
};

// Kind of definition a symbol ends up with.
enum LKind : u32 { K_NONE, K_UNDEF, K_WEAK, K_WEAKDYN, K_SEC, K_ABS, K_COMMON, K_DSO, K_LINKER, K_DISCARD };

// What the relocations need for a symbol.
enum LFlag : u32 {
    F_GOT = 1, F_PLT = 2, F_GOTTP = 4, F_CANON = 8, F_COPY = 16, F_IPLT = 32, F_DIRECT = 64, F_SYMDYN = 128, F_USED = 256, F_EXPORT = 512
};
// Facts about a global name, collected over all files.
enum LGlob : u32 { G_UNDEF = 1, G_WEAKREF = 2, G_DSO_REF = 4, G_DSO_STRONG = 8, G_HIDDEN = 16, G_PROTECTED = 32, G_TLSCOMMON = 64 };

enum LCnt : u32 { CN_ERR, CN_AT, CN_PULL, CN_GROUPS, CN_EXECSTACK, CN_COMPRESSED, CN_MERGE, CN_TEXTREL, CN_RELATIVE, CN_SYMDYN, CN_UNDEF, CN_COPY, CN_TLSCOMMON, CN_TLSLE, CN_COUNT = 16 };

struct CopySym { u32 sid, file; u64 value, size; u32 off, rep; };
struct EhRec { u32 eh, in, size, out, cie; u32 enc; }; // cie: output offset of the CIE, NONE for a CIE itself
struct ShortName { const char* s; u32 len; };

struct Unpacked { u32 sec, off, align; u64 size; }; // decompressed section
// A name the linker itself asks about or defines.
struct QSym { u32 name, claim, gid, kind, shndx, found; u64 value; }; // claim: K_LINKER or K_ABS to define it if no file does

struct LCtx {
    // Inputs
    const u8* blob; const LFile* files; u32 nfiles; u32* round; u8* needed; const u32* ver_str; const u32* gbases;
    u32 G, GA; u64 seed;                      // globals in all files; the same plus versioned aliases
    const u32* wrap; u32 nwrap;               // name offsets: {name, replacement} pairs
    u32* cnt; LErr* err;
    // Name table
    u32 *in_file, *in_name; u64* in_hash; u32 *in_gid, *flag; u32* scan;
    u64* ht_key; u32* ht_first; u32* ht_gid; u32 ht_mask;
    u32 N; u32* rep;                          // names, and the first input global of each
    // Resolution, per name
    u32 *live_best, *ext_best, *dso_best, *gfl; u64* com_size; u32* com_align;
    u32 cur;                                  // round being processed
    // Linked files
    const u32 *lf, *lf_s, *lf_l; u32 nlive; u32 S, L, NS;
    GSec* sec; u32* grp_first; u64* grp_key; u32 grp_mask;
    // Output sections
    u64* on_key; u32 *on_rep, *on_flags, *on_align, *on_count, *on_known; const u32* slot_osec;
    u32 *sk, *sv; Place *pl, *plo; u64* osec_end; u32* osec_first;
    const u64 *osec_addr, *osec_foff; const u32* osec_shndx; const u32* osec_flags; u32 nosec;
    // Merged sections
    u32 M, C, P; const u32 *m_sec, *m_pool, *m_cbase; u32 *m_pbase; u32 *mc_cnt, *mc_off;
    u32 *p_off, *p_len, *p_m, *p_rep; u64 *p_hash, *p_out; u64* pt_key; u32* pt_first; u32 pt_mask;
    u64* pool_end; const u64 *pool_addr, *pool_foff; const u32 *pool_align;
    // .eh_frame
    u32 E; const u32* e_sec; V8 *e_cnt, *e_off; EhRec* rec; u32 nrec; u64 eh_addr, eh_foff;
    // Symbols: names first, then the local symbols of all linked files
    u32 *s_kind, *s_def, *s_type, *s_sec, *s_flags, *s_undef; u64* s_val; V8 *s_cnt, *s_idx; V8 *t_cnt, *t_idx;
    u32 *copy_off, *dynidx; CopySym* copies; u32 ncopies; const CopySym* copy_groups; u32 ncopy_groups;
    u32 *e_sid, *e_hash, *e_order, *e_key; u32 nexp, nimp, nbuckets, bloom_words;
    // Relocations
    u32 R; u32 *rbase, *r_rel, *r_sym;
    // Output
    u8* img; u64 img_size; u64 img_base;
    u64 got_addr, got_foff, plt_addr, plt_foff, copy_base, common_base, tcommon_base, rela_foff, relaplt_foff, dynsym_foff, dynstr_foff, versym_foff, hash_foff;
    u64 symtab_foff, strtab_foff, ehhdr_foff, ehhdr_addr; u32 ngot, ngottp, nplt, niplt, nrelative, nrel_sec, nsym_sec, nsym_got, nlocalsym;
    u32 dynstr_size;
    u64 tls_start, tp; const u16* ver_map; u32 bss_shndx, tbss_shndx;
    u32 *h_key, *h_val;
    QSym* q; const Unpacked* unpacked;
    // Options
    u32 pie, dynamic, relax, export_all, allow_multiple, strip_debug, allow_undefined;
};

#define LK_KERNEL(name) __global__ void name(LCtx c, u32 n)
#define LK_THREAD u32 t = blockIdx.x * LK_BLOCK + threadIdx.x; if (t >= n) return

// ---- Small helpers ----
template <typename T> __device__ __forceinline__ T rd(const void* p) { T v; __builtin_memcpy(&v, p, sizeof(T)); return v; }
template <typename T> __device__ __forceinline__ void wr(void* p, T v) { __builtin_memcpy(p, &v, sizeof(T)); }

__device__ inline void lk_error(const LCtx& c, u32 code, u32 file, u32 sec, u32 sid, u64 a = 0, u64 b = 0) {
    u32 i = atomicAdd(&c.cnt[CN_ERR], 1u);
    if (i < LK_MAX_ERR) c.err[i] = LErr{code, file, sec, sid, a, b};
}
__device__ inline bool str_eq(const char* s, const char* lit) { while (*lit) if (*s++ != *lit++) return false; return !*s; }
__device__ inline bool str_starts(const char* s, const char* lit) { while (*lit) if (*s++ != *lit++) return false; return true; }
// Last index whose base is <= x, for bases[0] = 0 and ascending order.
__device__ inline u32 last_le(const u32* bases, u32 n, u32 x) {
    u32 lo = 0, hi = n;
    while (hi - lo > 1) { u32 m = (lo + hi) / 2; if (bases[m] <= x) lo = m; else hi = m; }
    return lo;
}
__host__ __device__ inline u64 mix64(u64 h) { h ^= h >> 32; h *= 0xd6e8feb86659fd93ull; h ^= h >> 32; h *= 0xd6e8feb86659fd93ull; h ^= h >> 32; return h; }

// A name is `a`, or `a@b` when b is set. foo@@V in an object defines the default version, plain foo.
struct NameIt {
    const char *p, *q;
    __host__ __device__ char next() {
        char ch = *p;
        if (ch == '@' && p[1] == '@') ch = 0;
        if (ch) { p++; return ch; }
        if (!q) return 0;
        p = q; q = nullptr;
        return '@';
    }
};
__host__ __device__ inline u64 hash_name(NameIt it, u64 seed) {
    u64 h = 14695981039346656037ull ^ seed;
    while (char ch = it.next()) h = (h ^ (u8)ch) * 1099511628211ull;
    h = mix64(h);
    return h ? h : 1;
}
__device__ inline bool same_name(NameIt a, NameIt b) {
    for (;;) { char x = a.next(), y = b.next(); if (x != y) return false; if (!x) return true; }
}
// Finds or claims the slot of a key in an open-addressing table. Keys never change
// once set, so a plain read that sees one is final; a stale 0 is settled by the CAS.
__device__ inline u32 ht_insert(u64* keys, u32 mask, u64 h) {
    u32 s = (u32)h & mask;
    for (;;) {
        u64 k = *(volatile u64*)&keys[s];
        if (!k) k = atomicCAS((unsigned long long*)&keys[s], 0ull, (unsigned long long)h);
        if (!k || k == h) return s;
        s = (s + 1) & mask;
    }
}
__device__ inline u32 ht_find(const u64* keys, u32 mask, u64 h) {
    for (u32 s = (u32)h & mask;; s = (s + 1) & mask) { if (keys[s] == h) return s; if (!keys[s]) return NONE; }
}

__device__ inline const Elf64_Sym& sym_at(const LCtx& c, const LFile& f, u32 k) { return ((const Elf64_Sym*)(c.blob + f.symoff))[k]; }
__device__ inline const Elf64_Sym& global_sym(const LCtx& c, u32 i) { const LFile& f = c.files[c.in_file[i]]; return sym_at(c, f, f.nlocal + i - f.gbase); }
__device__ inline bool is_common(const Elf64_Sym& s) { return s.st_shndx == SHN_COMMON || s.st_shndx == 0xff02 /* SHN_X86_64_LCOMMON */; }
__device__ inline u32 sym_shndx(const LCtx& c, const LFile& f, u32 k) {
    u32 x = sym_at(c, f, k).st_shndx;
    return x == SHN_XINDEX && f.shndxoff ? rd<u32>(c.blob + f.shndxoff + 4 * k) : x;
}
__device__ inline NameIt input_name(const LCtx& c, u32 i) {
    NameIt r{(const char*)c.blob + c.in_name[i], nullptr};
    if (i >= c.G) {
        const LFile& f = c.files[c.in_file[i - c.G]];
        u32 v = rd<u16>(c.blob + f.versym + 2 * (f.nlocal + i - c.G - f.gbase)) & 0x7fff;
        r.q = (const char*)c.blob + c.ver_str[f.verbase + v];
    }
    return r;
}
__device__ inline bool is_live(const LCtx& c, u32 f) { return c.round[f] != NONE; }

// ---- Reading object files ----
LK_KERNEL(k_file_hdr) {
    LK_THREAD;
    LFile f = c.files[t];
    if (f.is_dso) return;
    const u8* d = c.blob + f.off;
    const Elf64_Ehdr* eh = (const Elf64_Ehdr*)d;
    LFile* out = (LFile*)&c.files[t];
    if (eh->e_ident[EI_CLASS] != ELFCLASS64 || eh->e_ident[EI_DATA] != ELFDATA2LSB || eh->e_machine != EM_X86_64) { lk_error(c, LE_NOT_X86, t, NONE, NONE); return; }
    if (eh->e_type != ET_REL) { lk_error(c, LE_NOT_REL, t, NONE, NONE); return; }
    if (!eh->e_shoff) { out->shnum = 0; return; }
    if (eh->e_shoff & 7 || eh->e_shoff > f.size || f.size - eh->e_shoff < 64 || eh->e_shentsize != 64) { lk_error(c, LE_DAMAGED, t, NONE, NONE, 1); return; }
    const Elf64_Shdr* sh = (const Elf64_Shdr*)(d + eh->e_shoff);
    u64 num = eh->e_shnum ? eh->e_shnum : sh[0].sh_size;
    u32 str = eh->e_shstrndx == SHN_XINDEX ? sh[0].sh_link : eh->e_shstrndx;
    if (num > (f.size - eh->e_shoff) / 64 || str >= num || sh[str].sh_offset > f.size || sh[str].sh_size > f.size - sh[str].sh_offset ||
        !sh[str].sh_size || d[sh[str].sh_offset + sh[str].sh_size - 1]) { lk_error(c, LE_DAMAGED, t, NONE, NONE, 2); return; }
    out->shoff = f.off + (u32)eh->e_shoff; out->shnum = (u32)num; out->shstr = f.off + (u32)sh[str].sh_offset; out->shstrsz = (u32)sh[str].sh_size;
    u64 shndx_size = 0;
    for (u32 i = 1; i < num; i++) {
        u32 ty = sh[i].sh_type;
        if (ty != SHT_SYMTAB && ty != SHT_SYMTAB_SHNDX) continue;
        if (sh[i].sh_offset > f.size || sh[i].sh_size > f.size - sh[i].sh_offset) { lk_error(c, LE_DAMAGED, t, i, NONE, 3); return; }
        if (ty == SHT_SYMTAB_SHNDX) { out->shndxoff = f.off + (u32)sh[i].sh_offset; shndx_size = sh[i].sh_size; continue; }
        u32 l = sh[i].sh_link, ns = (u32)(sh[i].sh_size / 24);
        if (l >= num || sh[i].sh_offset & 7 || sh[i].sh_info > ns || sh[l].sh_offset > f.size || sh[l].sh_size > f.size - sh[l].sh_offset ||
            !sh[l].sh_size || d[sh[l].sh_offset + sh[l].sh_size - 1]) { lk_error(c, LE_DAMAGED, t, i, NONE, 4); return; }
        out->symoff = f.off + (u32)sh[i].sh_offset; out->nsym = ns; out->nlocal = sh[i].sh_info;
        out->stroff = f.off + (u32)sh[l].sh_offset; out->strsz = (u32)sh[l].sh_size;
    }
    if (out->shndxoff && shndx_size / 4 < out->nsym) lk_error(c, LE_DAMAGED, t, NONE, NONE, 15);
}

LK_KERNEL(k_hash) {
    LK_THREAD;
    u32 fi = last_le(c.gbases, c.nfiles, t);
    // Files without globals share their base with the next file; the last one owns it.
    const LFile& f = c.files[fi];
    c.in_file[t] = fi;
    u32 k = f.nlocal + t - f.gbase;
    const Elf64_Sym& s = sym_at(c, f, k);
    if (s.st_name >= f.strsz) { lk_error(c, LE_DAMAGED, fi, NONE, NONE, 5); c.in_hash[t] = 0; c.in_name[t] = f.stroff; return; }
    u32 name = f.stroff + s.st_name;
    u64 h = 0;
    const char* p = (const char*)c.blob + name;
    if (f.is_dso) {
        // A hidden version (foo@V rather than foo@@V) only answers to its full name.
        u32 v = f.versym ? rd<u16>(c.blob + f.versym + 2 * k) : 1;
        if (*p && (s.st_shndx == SHN_UNDEF || (!(v & 0x8000) && v != 0)) && ELF64_ST_BIND(s.st_info) != STB_LOCAL) h = hash_name(NameIt{p, nullptr}, c.seed);
    } else if (*p) {
        h = hash_name(NameIt{p, nullptr}, c.seed);
        if (s.st_shndx == SHN_UNDEF) for (u32 i = 0; i < c.nwrap; i++) {
            const char* from = (const char*)c.blob + c.wrap[2 * i];
            if (!same_name(NameIt{p, nullptr}, NameIt{from, nullptr})) continue;
            name = c.wrap[2 * i + 1];
            h = hash_name(NameIt{(const char*)c.blob + name, nullptr}, c.seed);
            break;
        }
        const char* q = p;
        while (*q && *q != '@') q++;
        if (*q && q[1] != '@') atomicOr(&c.cnt[CN_AT], 1u);
        if (p[0] == '_' && p[1] == '_' && p[2] == 'g' && str_eq(p, "__gnu_lto_slim")) lk_error(c, LE_LTO, fi, NONE, NONE);
    }
    c.in_hash[t] = h; c.in_name[t] = name;
}
// Versioned names of library symbols, only needed when an object asks for foo@V.
LK_KERNEL(k_hash_alias) {
    LK_THREAD;
    u32 i = c.G + t;
    c.in_name[i] = c.in_name[t]; c.in_hash[i] = 0;
    const LFile& f = c.files[c.in_file[t]];
    if (!f.is_dso || !f.versym) return;
    u32 k = f.nlocal + t - f.gbase;
    const Elf64_Sym& s = sym_at(c, f, k);
    u32 v = rd<u16>(c.blob + f.versym + 2 * k) & 0x7fff;
    if (s.st_shndx == SHN_UNDEF || v < 2 || v >= f.nver || !c.ver_str[f.verbase + v]) return;
    c.in_hash[i] = hash_name(input_name(c, i), c.seed);
}
LK_KERNEL(k_intern) {
    LK_THREAD;
    u64 h = c.in_hash[t];
    if (!h) { c.in_gid[t] = NONE; return; }
    u32 s = ht_insert(c.ht_key, c.ht_mask, h);
    c.in_gid[t] = s;
    // Reading first keeps thousands of uses of one name from queueing on the same atomic.
    if (*(volatile u32*)&c.ht_first[s] > t) atomicMin(&c.ht_first[s], t);
}
LK_KERNEL(k_first) { LK_THREAD; u32 s = c.in_gid[t]; c.flag[t] = s != NONE && c.ht_first[s] == t; }
LK_KERNEL(k_number) { LK_THREAD; if (c.flag[t]) { c.ht_gid[c.in_gid[t]] = c.scan[t]; c.rep[c.scan[t]] = t; } }
LK_KERNEL(k_gid) {
    LK_THREAD;
    u32 s = c.in_gid[t];
    if (s == NONE) return;
    u32 g = c.ht_gid[s];
    c.in_gid[t] = g;
    // Two names with one hash would silently become one symbol.
    if (c.rep[g] != t && !same_name(input_name(c, t), input_name(c, c.rep[g]))) lk_error(c, LE_HASH, NONE, NONE, g);
}
// ---- Symbol resolution ----
// Candidates are ordered by class, then by position on the command line. As in ld, a
// common symbol wins over a weak definition.
static constexpr u32 CLASS_SHIFT = 30, IDX_MASK = (1u << CLASS_SHIFT) - 1;
__device__ inline u32 def_rank(const Elf64_Sym& s, u32 i) {
    u32 cls = is_common(s) ? 1u : ELF64_ST_BIND(s.st_info) == STB_WEAK ? 2u : 0u;
    return cls << CLASS_SHIFT | i;
}
LK_KERNEL(k_ext) { // definitions in libraries, and in archive members not linked yet
    LK_THREAD;
    u32 g = c.in_gid[t];
    if (g == NONE) return;
    u32 i = t < c.G ? t : t - c.G, f = c.in_file[i];
    const Elf64_Sym& s = global_sym(c, i);
    if (c.files[f].is_dso) {
        if (s.st_shndx != SHN_UNDEF) { atomicMin(&c.ext_best[g], i); atomicMin(&c.dso_best[g], i); }
        else atomicOr(&c.gfl[g], ELF64_ST_BIND(s.st_info) == STB_WEAK ? (u32)G_DSO_REF : (u32)(G_DSO_REF | G_DSO_STRONG));
    } else if (c.files[f].lazy && s.st_shndx != SHN_UNDEF) atomicMin(&c.ext_best[g], i);
}
__device__ inline void add_symbol(const LCtx& c, u32 i, u32 g, const Elf64_Sym& s, bool defined) {
    u32 fl = 0;
    if (!defined) fl = ELF64_ST_BIND(s.st_info) == STB_WEAK ? G_WEAKREF : G_UNDEF;
    else {
        atomicMin(&c.live_best[g], def_rank(s, i));
        if (is_common(s)) {
            atomicMax((unsigned long long*)&c.com_size[g], (unsigned long long)s.st_size);
            atomicMax(&c.com_align[g], (u32)s.st_value);
            if (ELF64_ST_TYPE(s.st_info) == STT_TLS) { fl |= G_TLSCOMMON; atomicOr(&c.cnt[CN_TLSCOMMON], 1u); }
        }
    }
    u32 v = ELF64_ST_VISIBILITY(s.st_other);
    if (v == STV_HIDDEN || v == STV_INTERNAL) fl |= G_HIDDEN; else if (v == STV_PROTECTED) fl |= G_PROTECTED;
    if (fl && (*(volatile u32*)&c.gfl[g] & fl) != fl) atomicOr(&c.gfl[g], fl);
}
LK_KERNEL(k_mark) { // symbols of the files that joined in this round
    LK_THREAD;
    u32 f = c.in_file[t], g = c.in_gid[t];
    if (g == NONE || c.round[f] != c.cur || c.files[f].is_dso) return;
    const Elf64_Sym& s = global_sym(c, t);
    add_symbol(c, t, g, s, s.st_shndx != SHN_UNDEF);
}
LK_KERNEL(k_pull) { // link the archive members they need
    LK_THREAD;
    u32 f = c.in_file[t], g = c.in_gid[t];
    if (g == NONE || c.round[f] != c.cur || c.files[f].is_dso) return;
    const Elf64_Sym& s = global_sym(c, t);
    u32 lb = c.live_best[g], x = c.ext_best[g];
    bool common = lb != NONE && lb >> CLASS_SHIFT == 1;
    if (x == NONE || (lb != NONE && !common)) return;
    if (s.st_shndx == SHN_UNDEF ? ELF64_ST_BIND(s.st_info) == STB_WEAK && !common : !common) return;
    u32 fx = c.in_file[x];
    if (c.files[fx].is_dso || (common && is_common(global_sym(c, x)))) return;
    if (atomicCAS(&c.round[fx], NONE, c.cur + 1) == NONE) atomicAdd(&c.cnt[CN_PULL], 1u);
}
LK_KERNEL(k_needed) { // libraries that satisfy a non-weak reference
    LK_THREAD;
    u32 f = c.in_file[t], g = c.in_gid[t];
    if (g == NONE || c.files[f].is_dso || !is_live(c, f)) return;
    const Elf64_Sym& s = global_sym(c, t);
    if (s.st_shndx != SHN_UNDEF || ELF64_ST_BIND(s.st_info) == STB_WEAK || c.live_best[g] != NONE || c.dso_best[g] == NONE || c.gfl[g] & G_HIDDEN) return;
    c.needed[c.in_file[c.dso_best[g]]] = 1;
}
LK_KERNEL(k_pull_dso) { // members that only a library needs
    LK_THREAD;
    u32 f = c.in_file[t], g = c.in_gid[t];
    if (g == NONE || !c.files[f].is_dso || (c.files[f].as_needed && !c.needed[f])) return;
    const Elf64_Sym& s = global_sym(c, t);
    if (s.st_shndx != SHN_UNDEF || ELF64_ST_BIND(s.st_info) == STB_WEAK || c.live_best[g] != NONE || c.dso_best[g] != NONE || c.ext_best[g] == NONE) return;
    if (atomicCAS(&c.round[c.in_file[c.ext_best[g]]], NONE, c.cur + 1) == NONE) atomicAdd(&c.cnt[CN_PULL], 1u);
}

// Symbols a library needs and nobody has: the program could not start. The host makes
// sure that no library has them under an old version, which is not in the name table.
LK_KERNEL(k_dso_undefined) {
    LK_THREAD;
    u32 f = c.in_file[t], g = c.in_gid[t];
    if (g == NONE || !c.files[f].closed || (c.files[f].as_needed && !c.needed[f])) return;
    const Elf64_Sym& s = global_sym(c, t);
    if (s.st_shndx != SHN_UNDEF || ELF64_ST_BIND(s.st_info) == STB_WEAK || c.dso_best[g] != NONE || c.live_best[g] != NONE) return;
    lk_error(c, LE_DSO_UNDEFINED, f, NONE, NONE, s.st_name);
}

// ---- Sections of the linked files ----
LK_KERNEL(k_unpacked) {
    LK_THREAD;
    const Unpacked& u = c.unpacked[t];
    GSec& s = c.sec[u.sec];
    s.off = u.off; s.size = u.size; s.align = u.align; s.flags &= ~(u32)SHF_COMPRESSED;
}
__device__ inline const Elf64_Shdr& shdr_at(const LCtx& c, const LFile& f, u32 i) { return ((const Elf64_Shdr*)(c.blob + f.shoff))[i]; }
__device__ inline const char* sec_name(const LCtx& c, const GSec& s) { const LFile& f = c.files[s.file]; return (const char*)c.blob + f.shstr + shdr_at(c, f, s.shndx).sh_name; }

// Input sections named <known> or <known>.anything go to one output section.
static constexpr u32 KNOWN_SECTIONS = 17;
__host__ __device__ inline const char* known_section(u32 i) {
    switch (i) {
    case 0: return ".text"; case 1: return ".rodata"; case 2: return ".data.rel.ro"; case 3: return ".data"; case 4: return ".bss";
    case 5: return ".tdata"; case 6: return ".tbss"; case 7: return ".init_array"; case 8: return ".fini_array"; case 9: return ".preinit_array";
    case 10: return ".gcc_except_table"; case 11: return ".ctors"; case 12: return ".dtors"; case 13: return ".lrodata"; case 14: return ".ldata"; case 15: return ".lbss";
    default: return ".eh_frame";
    }
}
static constexpr u32 KNOWN_EH = 16;
__device__ inline u32 known_prefix(const char* s) {
    if (s[0] != '.') return NONE;
    if (str_starts(s, ".gnu.linkonce.")) {
        const char* p = s + 14;
        if (p[1] != '.') return NONE;
        return p[0] == 't' ? 0 : p[0] == 'r' ? 1 : p[0] == 'd' ? 3 : p[0] == 'b' ? 4 : NONE;
    }
    for (u32 i = 0; i < KNOWN_SECTIONS; i++) {
        const char *p = s, *q = known_section(i);
        while (*q && *p == *q) { p++; q++; }
        if (!*q && (!*p || (*p == '.' && i != KNOWN_EH))) return i;
    }
    return NONE;
}
LK_KERNEL(k_sec_init) { LK_THREAD; c.sec[t].rela_off = 0; c.sec[t].nrel = 0; }
LK_KERNEL(k_sec) {
    LK_THREAD;
    u32 li = last_le(c.lf_s, c.nlive, t), fi = c.lf[li];
    const LFile& f = c.files[fi];
    GSec& s = c.sec[t];
    u32 i = t - f.sbase;
    const Elf64_Shdr& h = shdr_at(c, f, i);
    s.file = fi; s.shndx = i; s.off = f.off + (u32)h.sh_offset; s.type = h.sh_type; s.size = h.sh_size; s.flags = (u32)h.sh_flags;
    s.align = h.sh_addralign ? (u32)h.sh_addralign : 1; s.entsize = (u32)h.sh_entsize; s.osec = NONE; s.live = 0; s.merge = NONE; s.out_off = 0;
    if (h.sh_type == SHT_NULL) return;
    if (h.sh_name >= f.shstrsz) { lk_error(c, LE_DAMAGED, fi, NONE, NONE, 16); return; }
    if (h.sh_type != SHT_NOBITS && (h.sh_offset > f.size || h.sh_size > f.size - h.sh_offset)) { lk_error(c, LE_DAMAGED, fi, t, NONE, 6); return; }
    if (h.sh_addralign & (h.sh_addralign - 1) || h.sh_addralign > (1u << 30)) { lk_error(c, LE_DAMAGED, fi, t, NONE, 7); return; }
    switch (h.sh_type) {
    case SHT_SYMTAB: case SHT_STRTAB: case SHT_SYMTAB_SHNDX: return;
    case SHT_GROUP: atomicAdd(&c.cnt[CN_GROUPS], 1u); return;
    case SHT_REL: if (h.sh_size) lk_error(c, LE_REL_SECTION, fi, t, NONE); return;
    case SHT_RELA: {
        if (h.sh_info >= f.shnum || h.sh_size % 24 || h.sh_offset & 7) { lk_error(c, LE_DAMAGED, fi, t, NONE, 8); return; }
        if (!h.sh_size) return;
        GSec& o = c.sec[f.sbase + h.sh_info];
        if (atomicExch(&o.nrel, (u32)(h.sh_size / 24))) lk_error(c, LE_TWO_RELA, fi, t, NONE);
        o.rela_off = s.off;
        return;
    }
    case SHT_PROGBITS: case SHT_NOBITS: case SHT_NOTE: case SHT_INIT_ARRAY: case SHT_FINI_ARRAY: case SHT_PREINIT_ARRAY: case 0x70000001 /* SHT_X86_64_UNWIND */: break;
    default:
        // .sframe is an optional stack-trace format; nothing at run time depends on it.
        if (h.sh_flags & SHF_ALLOC && h.sh_type != 0x6ffffff4 /* SHT_GNU_SFRAME */) lk_error(c, LE_SECTION_TYPE, fi, t, NONE, h.sh_type);
        return;
    }
    if (h.sh_flags & SHF_EXCLUDE) return;
    const char* nm = sec_name(c, s);
    if (nm[0] == '.') {
        if (str_eq(nm, ".note.GNU-stack")) { if (h.sh_flags & SHF_EXECINSTR) atomicOr(&c.cnt[CN_EXECSTACK], 1u); return; }
        // .note.gnu.property promises CPU protections (IBT, SHSTK) that only hold
        // when every object has it, so leaving it out is always correct.
        if (str_eq(nm, ".note.gnu.property") || str_eq(nm, ".sframe") || str_starts(nm, ".gnu.warning") || str_starts(nm, ".gnu.lto_") ||
            str_eq(nm, ".gnu_debuglink") || str_eq(nm, ".note.gnu.build-id") || str_eq(nm, ".llvm_addrsig")) return;
        if (c.strip_debug && !(h.sh_flags & SHF_ALLOC) && (str_starts(nm, ".debug") || str_starts(nm, ".zdebug") || str_starts(nm, ".stab"))) return;
    }
    if (h.sh_flags & SHF_COMPRESSED) {
        if (h.sh_flags & SHF_ALLOC) { lk_error(c, LE_COMPRESSED_ALLOC, fi, t, NONE); return; }
        atomicAdd(&c.cnt[CN_COMPRESSED], 1u); // the host decodes these and then points `off` at the result
    }
    if (h.sh_type == SHT_NOBITS && known_prefix(nm) == KNOWN_EH) { lk_error(c, LE_EH_FRAME, fi, t, NONE); return; }
    if (h.sh_flags & SHF_WRITE && h.sh_flags & SHF_EXECINSTR) { lk_error(c, LE_WX, fi, t, NONE); return; }
    s.live = 1;
}
__device__ inline const char* group_name(const LCtx& c, const GSec& s) {
    const LFile& f = c.files[s.file];
    const Elf64_Shdr& h = shdr_at(c, f, s.shndx);
    const Elf64_Sym& y = sym_at(c, f, h.sh_info < f.nsym ? h.sh_info : 0);
    // Old assemblers name a group after a section symbol, which has no name of its own.
    if (ELF64_ST_TYPE(y.st_info) == STT_SECTION && y.st_shndx < f.shnum) return (const char*)c.blob + f.shstr + shdr_at(c, f, y.st_shndx).sh_name;
    return (const char*)c.blob + f.stroff + (y.st_name < f.strsz ? y.st_name : 0);
}
__device__ inline bool is_comdat(const LCtx& c, const GSec& s) { return s.type == SHT_GROUP && s.size >= 4 && rd<u32>(c.blob + s.off) & 1 /* GRP_COMDAT */; }
LK_KERNEL(k_group_claim) {
    LK_THREAD;
    GSec& s = c.sec[t];
    if (!is_comdat(c, s)) return;
    s.merge = ht_insert(c.grp_key, c.grp_mask, hash_name(NameIt{group_name(c, s), nullptr}, c.seed));
    atomicMin(&c.grp_first[s.merge], t);
}
LK_KERNEL(k_group_drop) { // the first group of each name stays
    LK_THREAD;
    GSec& s = c.sec[t];
    if (!is_comdat(c, s)) return;
    u32 first = c.grp_first[s.merge];
    s.merge = NONE;
    if (first == t) return;
    if (!same_name(NameIt{group_name(c, s), nullptr}, NameIt{group_name(c, c.sec[first]), nullptr})) { lk_error(c, LE_HASH, s.file, t, NONE); return; }
    const LFile& f = c.files[s.file];
    for (u32 k = 1; k < s.size / 4; k++) { u32 m = rd<u32>(c.blob + s.off + 4 * k); if (m < f.shnum) c.sec[f.sbase + m].live = 0; }
}

// Second resolution pass: now a definition in a dropped group only counts as a reference.
LK_KERNEL(k_reset_refs) { LK_THREAD; c.gfl[t] &= G_DSO_REF | G_DSO_STRONG; }
LK_KERNEL(k_resolve) {
    LK_THREAD;
    u32 f = c.in_file[t], g = c.in_gid[t];
    if (g == NONE || c.files[f].is_dso || !is_live(c, f)) return;
    const Elf64_Sym& s = global_sym(c, t);
    const LFile& F = c.files[f];
    u32 x = sym_shndx(c, F, F.nlocal + t - F.gbase);
    bool def = x != SHN_UNDEF;
    if (def && (s.st_shndx < SHN_LORESERVE || s.st_shndx == SHN_XINDEX)) {
        if (x >= F.shnum) { lk_error(c, LE_DAMAGED, f, NONE, g, 9); return; }
        def = c.sec[F.sbase + x].live;
    }
    if (is_common(s) && (s.st_value & (s.st_value - 1) || s.st_value >> 30 || s.st_size >> 40)) { lk_error(c, LE_DAMAGED, f, NONE, g, 17); return; }
    add_symbol(c, t, g, s, def);
}
LK_KERNEL(k_duplicates) {
    LK_THREAD;
    u32 f = c.in_file[t], g = c.in_gid[t];
    if (g == NONE || c.files[f].is_dso || !is_live(c, f)) return;
    const Elf64_Sym& s = global_sym(c, t);
    u32 lb = c.live_best[g];
    if (s.st_shndx == SHN_UNDEF || is_common(s) || ELF64_ST_BIND(s.st_info) != STB_GLOBAL || lb >> CLASS_SHIFT || lb == t) return;
    const LFile& F = c.files[f];
    u32 x = sym_shndx(c, F, F.nlocal + t - F.gbase);
    if (x < F.shnum && !c.sec[F.sbase + x].live) return;
    lk_error(c, LE_MULTIPLE, f, NONE, g, c.in_file[lb]);
}
LK_KERNEL(k_kind) { // what each name, then each local symbol, stands for
    LK_THREAD;
    u32 kind = K_NONE, def = NONE, type = 0, sec = NONE;
    c.s_flags[t] = 0; c.s_undef[t] = NONE; c.s_val[t] = 0; c.copy_off[t] = NONE; c.dynidx[t] = 0;
    const LFile* f = nullptr; u32 k = 0;
    if (t < c.N) {
        u32 lb = c.live_best[t], fl = c.gfl[t], d = c.dso_best[t];
        if (lb != NONE) {
            def = lb & IDX_MASK;
            f = &c.files[c.in_file[def]]; k = f->nlocal + def - f->gbase;
            if (lb >> CLASS_SHIFT == 1) { kind = K_COMMON; type = fl & G_TLSCOMMON ? STT_TLS : STT_OBJECT; f = nullptr; }
        } else if (fl & (G_UNDEF | G_WEAKREF)) {
            bool usable = d != NONE && !(fl & G_HIDDEN);
            if (usable) { const u32 df = c.in_file[d]; usable = c.needed[df] || !c.files[df].as_needed; }
            if (usable) { kind = K_DSO; def = d; type = ELF64_ST_TYPE(global_sym(c, d).st_info); }
            else kind = fl & G_UNDEF ? K_UNDEF : K_WEAK;
        }
    } else {
        u32 li = last_le(c.lf_l, c.nlive, t - c.N);
        f = &c.files[c.lf[li]]; k = t - c.N - f->lbase;
    }
    if (f) {
        const Elf64_Sym& s = sym_at(c, *f, k);
        u32 x = sym_shndx(c, *f, k);
        type = ELF64_ST_TYPE(s.st_info);
        c.s_val[t] = s.st_value;
        if (s.st_shndx == SHN_ABS || type == STT_FILE) kind = K_ABS;
        else if (x == SHN_UNDEF) kind = k ? K_WEAK : K_ABS; // symbol 0 stands for "no symbol", value 0
        else if (x >= f->shnum) { lk_error(c, LE_DAMAGED, f - c.files, NONE, t, 10); kind = K_ABS; }
        else { sec = f->sbase + x; kind = c.sec[sec].live ? K_SEC : K_DISCARD; }
    }
    c.s_kind[t] = kind; c.s_def[t] = def; c.s_type[t] = type; c.s_sec[t] = sec;
}

LK_KERNEL(k_lookup) {
    LK_THREAD;
    QSym& q = c.q[t];
    NameIt nm{(const char*)c.blob + q.name, nullptr};
    u32 s = ht_find(c.ht_key, c.ht_mask, hash_name(nm, c.seed));
    u32 g = s == NONE ? NONE : c.ht_gid[s];
    q.found = 0; q.gid = g; q.kind = K_NONE;
    if (g == NONE || !same_name(nm, input_name(c, c.rep[g]))) { q.gid = NONE; return; }
    u32 k = c.s_kind[g];
    // A library's own _end or _edata says nothing about this program.
    if (q.claim && (k == K_UNDEF || k == K_WEAK || k == K_DSO)) {
        c.s_kind[g] = k = q.claim; c.s_type[g] = STT_NOTYPE; c.s_def[g] = NONE; c.s_val[g] = q.value; q.found = 1;
    }
    q.kind = k;
}
// _TLS_MODULE_BASE_ is the one symbol the linker defines that is thread-local.
LK_KERNEL(k_tls_base) { LK_THREAD; const QSym& q = c.q[t]; if (q.found && str_eq((const char*)c.blob + q.name, "_TLS_MODULE_BASE_")) c.s_type[q.gid] = STT_TLS; }
LK_KERNEL(k_set_claimed) { LK_THREAD; const QSym& q = c.q[t]; if (q.found) { c.s_val[q.gid] = q.value; c.s_sec[q.gid] = q.shndx; } }
LK_KERNEL(k_get_value) { LK_THREAD; QSym& q = c.q[t]; if (!q.found && q.gid != NONE) q.value = c.s_val[q.gid]; }

// ---- Output sections ----
__device__ inline bool can_merge(const LCtx& c, const GSec& s) {
    if (!(s.flags & SHF_MERGE) || !s.entsize || s.entsize > 64 || s.nrel || s.type != SHT_PROGBITS || !s.size || s.size % s.entsize || s.size >> 31 || s.align > 4096) return false;
    if (s.flags & SHF_WRITE) return false;
    // Pieces are laid out at the section's alignment, which must also keep tables of constants dense.
    if (!(s.flags & SHF_STRINGS)) return s.entsize % s.align == 0;
    for (u32 k = 0; k < s.entsize; k++) if (c.blob[s.off + s.size - 1 - k]) return false;
    return true;
}
LK_KERNEL(k_osec_name) {
    LK_THREAD;
    GSec& s = c.sec[t];
    if (!s.live) return;
    const char* nm = sec_name(c, s);
    u32 kn = known_prefix(nm);
    if (!(s.flags & SHF_ALLOC)) kn = NONE;
    if (kn == 11 || kn == 12) kn -= 4; // .ctors and .dtors become .init_array and .fini_array
    u64 h = hash_name(NameIt{kn == NONE ? nm : known_section(kn), nullptr}, s.flags & SHF_ALLOC ? 1 : 2);
    u32 slot = (u32)h & (OS_SLOTS - 1), tries = 0;
    for (; tries < OS_SLOTS; tries++, slot = (slot + 1) & (OS_SLOTS - 1)) {
        u64 k = atomicCAS((unsigned long long*)&c.on_key[slot], 0ull, (unsigned long long)h);
        if (!k || k == h) break;
    }
    if (tries == OS_SLOTS) { lk_error(c, LE_OSEC_NAMES, s.file, t, NONE); return; }
    s.osec = slot;
    atomicMin(&c.on_rep[slot], t);
    atomicMin(&c.on_known[slot], kn);
    atomicOr(&c.on_flags[slot], (s.flags & (SHF_WRITE | SHF_ALLOC | SHF_EXECINSTR | SHF_TLS)) | (s.type != SHT_NOBITS ? 1u << 31 : 0));
    atomicMax(&c.on_align[slot], s.align);
    atomicAdd(&c.on_count[slot], 1u);
    if (kn == KNOWN_EH && s.flags & SHF_ALLOC) s.merge = 0; // position in the list of .eh_frame sections, set below
    else if (can_merge(c, s)) { s.live = 2; atomicAdd(&c.cnt[CN_MERGE], 1u); }
    if (s.size >> 40) lk_error(c, LE_TOO_BIG, s.file, t, NONE);
}
// Priority from a name such as .init_array.00100. ".ctors.N" counts the other way round.
__device__ inline u32 init_priority(const char* s) {
    bool ctors = str_starts(s, ".ctors") || str_starts(s, ".dtors");
    if (!ctors && !str_starts(s, ".init_array") && !str_starts(s, ".fini_array")) return 0;
    const char* p = s + (ctors ? 6 : 11);
    if (*p != '.' || p[1] < '0' || p[1] > '9') return 65536;
    u32 v = 0;
    for (p++; *p >= '0' && *p <= '9' && v < 65536; p++) v = v * 10 + *p - '0';
    if (v > 65535) v = 65535;
    return ctors ? 65535 - v : v;
}
LK_KERNEL(k_layout_key) {
    LK_THREAD;
    GSec& s = c.sec[t];
    c.sv[t] = t; c.sk[t] = NONE;
    if (!s.live) return;
    s.osec = c.slot_osec[s.osec];
    if (s.live == 1) c.sk[t] = s.osec << PRIO_BITS | init_priority(sec_name(c, s));
}
LK_KERNEL(k_place_sections) {
    LK_THREAD;
    u32 k = c.sk[t] >> PRIO_BITS;
    bool head = !t || c.sk[t - 1] >> PRIO_BITS != k;
    c.pl[t] = Place{0, 0, 1, head};
    if (c.sk[t] == NONE) return;
    const GSec& s = c.sec[c.sv[t]];
    c.pl[t].a = s.align; c.pl[t].b = s.size;
    if (head) c.osec_first[k] = t;
}
LK_KERNEL(k_placed_sections) {
    LK_THREAD;
    if (c.sk[t] == NONE) return;
    GSec& s = c.sec[c.sv[t]];
    u32 k = c.sk[t] >> PRIO_BITS;
    s.out_off = c.pl[t].head ? 0 : align_up(place_end(c.plo[t]), s.align);
    if (s.merge != NONE) s.merge = t - c.osec_first[k];
    if (t + 1 == n || c.sk[t + 1] >> PRIO_BITS != k) c.osec_end[k] = s.out_off + s.size;
}

// ---- Merging equal strings and constants ----
LK_KERNEL(k_merge_key) { // groups sections whose contents may share one pool
    LK_THREAD;
    const GSec& s = c.sec[t];
    c.sv[t] = t;
    c.sk[t] = s.live == 2 ? s.osec << 12 | (31 - __clz(s.align)) << 8 | (s.entsize & 127) << 1 | (s.flags & SHF_STRINGS ? 1 : 0) : NONE;
}
LK_KERNEL(k_merge_size) { LK_THREAD; c.flag[t] = (u32)c.sec[c.m_sec[t]].size; }
LK_KERNEL(k_merge_index) { LK_THREAD; c.sec[c.m_sec[t]].merge = t; }
__device__ inline bool piece_start(const u8* d, u32 pos, u32 es, bool strings) {
    if (pos % es) return false;
    if (!strings || !pos) return true;
    for (u32 k = 1; k <= es; k++) if (d[pos - k]) return false;
    return true;
}
template <typename Fn> __device__ inline void for_pieces(const LCtx& c, u32 t, u32& m, Fn fn) {
    m = last_le(c.m_cbase, c.M, t);
    const GSec& s = c.sec[c.m_sec[m]];
    u32 b = (t - c.m_cbase[m]) * MERGE_CHUNK, e = b + MERGE_CHUNK;
    if (e > s.size) e = (u32)s.size;
    for (; b < e; b++) if (piece_start(c.blob + s.off, b, s.entsize, s.flags & SHF_STRINGS)) fn(b);
}
LK_KERNEL(k_piece_count) { LK_THREAD; u32 m, k = 0; for_pieces(c, t, m, [&](u32) { k++; }); c.mc_cnt[t] = k; }
LK_KERNEL(k_piece_list) { LK_THREAD; u32 m, k = c.mc_off[t]; for_pieces(c, t, m, [&](u32 b) { c.p_off[k] = b; c.p_m[k] = m; k++; }); }
LK_KERNEL(k_piece_base) { LK_THREAD; c.m_pbase[t] = c.mc_off[c.m_cbase[t]]; }
LK_KERNEL(k_piece_hash) {
    LK_THREAD;
    u32 m = c.p_m[t], off = c.p_off[t];
    const GSec& s = c.sec[c.m_sec[m]];
    const u8* d = c.blob + s.off + off;
    u32 len = s.entsize;
    if (s.flags & SHF_STRINGS) len = (t + 1 < c.P && c.p_m[t + 1] == m ? c.p_off[t + 1] : (u32)s.size) - off;
    u64 h = 14695981039346656037ull ^ mix64(c.m_pool[m] + 1);
    for (u32 k = 0; k < len; k++) h = (h ^ d[k]) * 1099511628211ull;
    h = mix64(h); if (!h) h = 1;
    c.p_len[t] = len;
    u32 slot = ht_insert(c.pt_key, c.pt_mask, h);
    c.p_rep[t] = slot;
    if (*(volatile u32*)&c.pt_first[slot] > t) atomicMin(&c.pt_first[slot], t);
}
LK_KERNEL(k_piece_same) {
    LK_THREAD;
    u32 r = c.pt_first[c.p_rep[t]], m = c.p_m[t], pool = c.m_pool[m];
    if (r != t) {
        // On a hash collision the piece simply stays separate.
        bool same = c.p_len[r] == c.p_len[t] && c.m_pool[c.p_m[r]] == pool;
        const u8 *a = c.blob + c.sec[c.m_sec[m]].off + c.p_off[t], *b = c.blob + c.sec[c.m_sec[c.p_m[r]]].off + c.p_off[r];
        for (u32 k = 0; same && k < c.p_len[t]; k++) same = a[k] == b[k];
        if (!same) r = t;
    }
    c.p_hash[t] = r;
    c.pl[t] = Place{0, r == t ? c.p_len[t] : 0u, r == t ? c.pool_align[pool] : 1u, !t || c.m_pool[c.p_m[t - 1]] != pool};
}
LK_KERNEL(k_piece_placed) {
    LK_THREAD;
    u32 pool = c.m_pool[c.p_m[t]];
    c.p_rep[t] = (u32)c.p_hash[t];
    u64 at = c.pl[t].head ? 0 : align_up(place_end(c.plo[t]), c.pl[t].a);
    c.p_out[t] = at;
    if (t + 1 == c.P || c.m_pool[c.p_m[t + 1]] != pool) c.pool_end[pool] = at + c.pl[t].b;
}
// Offset in its pool of byte `off` of merged section m.
__device__ inline u64 merged_offset(const LCtx& c, u32 m, u64 off) {
    u32 b = c.m_pbase[m], e = m + 1 < c.M ? c.m_pbase[m + 1] : c.P;
    u32 p = b + last_le(c.p_off + b, e - b, (u32)off);
    return c.p_out[c.p_rep[p]] + (off - c.p_off[p]);
}

// ---- .eh_frame ----
// Records of functions that were dropped have to go, because their addresses would
// overlap others. The rest stay in order; only the CIE pointers and offsets change.
__device__ inline u32 sid_of(const LCtx& c, const LFile& f, u32 k) { return k < f.nlocal ? c.N + f.lbase + k : c.in_gid[f.gbase + k - f.nlocal]; }

template <typename Fn> __device__ inline void for_eh_records(const LCtx& c, u32 t, Fn fn) {
    const GSec& s = c.sec[c.e_sec[t]];
    const LFile& f = c.files[s.file];
    const u8* d = c.blob + s.off;
    const Elf64_Rela* r = (const Elf64_Rela*)(c.blob + s.rela_off);
    u32 pos = 0, ri = 0;
    while (pos + 4 <= s.size) {
        u32 len = rd<u32>(d + pos);
        if (!len) { pos += 4; continue; } // one terminator is written at the very end
        if (len == 0xffffffffu || len < 4 || len > s.size - pos - 4) { lk_error(c, LE_EH_FRAME, s.file, c.e_sec[t], NONE, pos); return; }
        u32 id = rd<u32>(d + pos + 4);
        bool live = true;
        if (id) {
            while (ri < s.nrel && r[ri].r_offset < pos + 8) ri++;
            u32 k = ri;
            if (k >= s.nrel || r[k].r_offset != pos + 8) for (k = 0; k < s.nrel && r[k].r_offset != pos + 8; k++);
            if (k < s.nrel) {
                u32 y = ELF64_R_SYM(r[k].r_info);
                if (y >= f.nsym) { lk_error(c, LE_DAMAGED, s.file, c.e_sec[t], NONE, 11); return; }
                if (y < f.nlocal) live = c.s_kind[sid_of(c, f, y)] != K_DISCARD;
                else { u32 x = sym_shndx(c, f, y); live = x < f.shnum && c.sec[f.sbase + x].live; }
            }
            if (id > pos + 4) { lk_error(c, LE_EH_FRAME, s.file, c.e_sec[t], NONE, pos); return; }
        }
        fn(pos, len + 4, id, live);
        pos += len + 4;
    }
}
LK_KERNEL(k_eh_count) {
    LK_THREAD;
    V8 v{};
    for_eh_records(c, t, [&](u32, u32 size, u32 id, bool live) { if (live) { v.v[0]++; v.v[1] += size; if (id) v.v[2]++; } });
    c.e_cnt[t] = v;
}
// How the addresses in a CIE's FDEs are written (DW_EH_PE_*).
__device__ inline u32 fde_encoding(const u8* cie, u32 size) {
    const u8 *p = cie + 8, *e = cie + size;
    u32 ver = *p++;
    const char* aug = (const char*)p;
    while (p < e && *p) p++;
    p++;
    if (aug[0] != 'z') return aug[0] ? 0xff : 0;
    auto leb = [&]() { while (p < e && *p & 0x80) p++; p++; };
    leb(); leb();
    if (ver == 1) p++; else leb();
    leb();
    for (const char* a = aug + 1; *a && p < e; a++) {
        if (*a == 'R') return *p;
        if (*a == 'L') p++;
        else if (*a == 'P') {
            u32 enc = *p++ & 0x7f;
            if ((enc & 0x70) == 0x50) return 0xff;
            u32 fmt = enc & 15;
            if (fmt == 0 || fmt == 4 || fmt == 12) p += 8; else if (fmt == 3 || fmt == 11) p += 4; else if (fmt == 2 || fmt == 10) p += 2; else leb();
        }
        else if (*a != 'S' && *a != 'B') return 0xff;
    }
    return 0;
}
LK_KERNEL(k_eh_list) {
    LK_THREAD;
    u32 first = c.e_off[t].v[0], k = first, out = c.e_off[t].v[1], last = NONE; // last: CIE used most recently
    const u8* d = c.blob + c.sec[c.e_sec[t]].off;
    for_eh_records(c, t, [&](u32 pos, u32 size, u32 id, bool live) {
        if (!live) return;
        EhRec r{t, pos, size, out, NONE, 0};
        if (id) {
            u32 cie = pos + 4 - id;
            if (last == NONE || c.rec[last].in != cie) {
                u32 j = k;
                while (j > first && !(c.rec[j - 1].in == cie && c.rec[j - 1].cie == NONE)) j--;
                if (j == first) { lk_error(c, LE_EH_FRAME, c.sec[c.e_sec[t]].file, c.e_sec[t], NONE, pos); return; }
                last = j - 1;
            }
            r.cie = c.rec[last].out; r.enc = c.rec[last].enc;
        } else r.enc = fde_encoding(d + pos, size);
        c.rec[k++] = r;
        out += size;
    });
}
// Output offset of a byte in .eh_frame section number e, or NONE if its record is gone.
__device__ inline u32 eh_offset(const LCtx& c, u32 e, u64 off) {
    u32 b = c.e_off[e].v[0], k = c.e_cnt[e].v[0];
    if (!k || off < c.rec[b].in) return c.e_off[e].v[1];
    u32 lo = 0, hi = k;
    while (hi - lo > 1) { u32 m = (lo + hi) / 2; if (c.rec[b + m].in <= off) lo = m; else hi = m; }
    const EhRec& r = c.rec[b + lo];
    if (off - r.in < r.size) return r.out + (u32)(off - r.in);
    return off >= c.sec[c.e_sec[e]].size ? c.e_off[e].v[1] + c.e_cnt[e].v[1] : NONE;
}

// ---- Relocations ----
enum : u32 { // newer than some copies of elf.h
    RX_GOTPCRELX = 41, RX_REX_GOTPCRELX = 42
};
__device__ inline bool is_tls_reloc(u32 t) { return (t >= R_X86_64_DTPMOD64 && t <= R_X86_64_TPOFF32) || (t >= R_X86_64_GOTPC32_TLSDESC && t <= R_X86_64_TLSDESC); }
__device__ inline u32 reloc_size(u32 t) {
    switch (t) {
    case R_X86_64_64: case R_X86_64_PC64: case R_X86_64_GOTOFF64: case R_X86_64_GOTPC64: case R_X86_64_GOT64: case R_X86_64_GOTPCREL64:
    case R_X86_64_GOTPLT64: case R_X86_64_PLTOFF64: case R_X86_64_SIZE64: case R_X86_64_DTPOFF64: case R_X86_64_TPOFF64: return 8;
    case R_X86_64_16: case R_X86_64_PC16: return 2;
    case R_X86_64_8: case R_X86_64_PC8: return 1;
    case R_X86_64_NONE: return 0;
    default: return 4;
    }
}
struct RelocAt { u32 s, k; const Elf64_Rela* r; const Elf64_Rela* prev; };
__device__ inline RelocAt reloc_at(const LCtx& c, u32 t) {
    RelocAt a;
    a.s = last_le(c.rbase, c.S, t); a.k = t - c.rbase[a.s];
    a.r = (const Elf64_Rela*)(c.blob + c.sec[a.s].rela_off) + a.k;
    a.prev = a.k ? a.r - 1 : nullptr;
    return a;
}
// The call to __tls_get_addr that follows a TLSGD or TLSLD relocation is replaced
// together with it.
__device__ inline bool is_tls_call(const RelocAt& a, u32 type) {
    if (!a.prev || (type != R_X86_64_PLT32 && type != R_X86_64_PC32 && type != R_X86_64_GOTPCREL && type != RX_GOTPCRELX && type != RX_REX_GOTPCRELX)) return false;
    u32 pt = ELF64_R_TYPE(a.prev->r_info); u64 d = a.r->r_offset - a.prev->r_offset;
    return (pt == R_X86_64_TLSGD && d == 8) || (pt == R_X86_64_TLSLD && (d == 5 || d == 6));
}
// Turning a load of an address from the GOT into the address itself. 0: keep the GOT.
__device__ inline u32 got_relax(const LCtx& c, u32 type, u32 kind, bool ifunc, const u8* p, i64 addend, u64 room_before) {
    if (!c.relax || (type != RX_GOTPCRELX && type != RX_REX_GOTPCRELX) || ifunc || addend != -4 || room_before < 2) return 0;
    if (kind != K_SEC && kind != K_COMMON && kind != K_LINKER) return 0;
    if (p[-2] == 0x8b && (p[-1] & 0xc7) == 0x05) return 1; // mov -> lea
    if (type == RX_GOTPCRELX && p[-2] == 0xff && p[-1] == 0x15) return 2; // call
    if (type == RX_GOTPCRELX && p[-2] == 0xff && p[-1] == 0x25) return 3; // jmp
    return 0;
}
__device__ inline bool gottp_relax(const u8* p, i64 addend, u64 room_before) {
    return addend == -4 && room_before >= 3 && (p[-3] == 0x48 || p[-3] == 0x4c) && (p[-2] == 0x8b || p[-2] == 0x03) && (p[-1] & 0xc7) == 0x05;
}
__device__ inline bool tls_code_ok(u32 type, const u8* p, u64 before, u64 after) { // `after` counts from p
    if (type == R_X86_64_TLSGD)
        return before >= 4 && after >= 12 && p[-4] == 0x66 && p[-3] == 0x48 && p[-2] == 0x8d && p[-1] == 0x3d && p[4] == 0x66 &&
               ((p[5] == 0x66 && p[6] == 0x48 && p[7] == 0xe8) || (p[5] == 0x48 && p[6] == 0xff && p[7] == 0x15) || (p[5] == 0x48 && p[6] == 0x67 && p[7] == 0xe8));
    if (type == R_X86_64_TLSLD)
        return before >= 3 && after >= 9 && p[-3] == 0x48 && p[-2] == 0x8d && p[-1] == 0x3d && (p[4] == 0xe8 || (after >= 10 && ((p[4] == 0xff && p[5] == 0x15) || (p[4] == 0x67 && p[5] == 0xe8))));
    if (type == R_X86_64_GOTPC32_TLSDESC) return before >= 3 && (p[-3] == 0x48 || p[-3] == 0x4c) && p[-2] == 0x8d && (p[-1] & 0xc7) == 0x05;
    return after >= 2 && p[0] == 0xff && p[1] == 0x10; // TLSDESC_CALL
}
__device__ inline u64 symbol_size(const LCtx& c, u32 sid) {
    if (sid >= c.N) { u32 li = last_le(c.lf_l, c.nlive, sid - c.N); const LFile& f = c.files[c.lf[li]]; return sym_at(c, f, sid - c.N - f.lbase).st_size; }
    if (c.s_kind[sid] == K_COMMON) return c.com_size[sid];
    return c.s_def[sid] == NONE ? 0 : global_sym(c, c.s_def[sid]).st_size;
}

LK_KERNEL(k_rel_count) { LK_THREAD; c.rbase[t] = t + 1 < n && c.sec[t].live == 1 ? c.sec[t].nrel : 0; }
LK_KERNEL(k_scan_relocs) { // what does each relocation need, and which stay for the dynamic loader?
    LK_THREAD;
    c.r_rel[t] = 0; c.r_sym[t] = 0;
    RelocAt a = reloc_at(c, t);
    const GSec& s = c.sec[a.s];
    const LFile& f = c.files[s.file];
    u32 type = ELF64_R_TYPE(a.r->r_info), y = ELF64_R_SYM(a.r->r_info);
    u64 off = a.r->r_offset; i64 add = a.r->r_addend;
    if (type == R_X86_64_NONE) return;
    if (y >= f.nsym || off > s.size || s.size - off < reloc_size(type) || s.type == SHT_NOBITS) { lk_error(c, LE_DAMAGED, s.file, a.s, NONE, 12); return; }
    u32 sid = sid_of(c, f, y);
    if (sid == NONE) { lk_error(c, LE_DAMAGED, s.file, a.s, NONE, 13); return; }
    bool alloc = s.flags & SHF_ALLOC;
    u32 kind = c.s_kind[sid], st = c.s_type[sid];
    if (!alloc) {
        // Debug information only holds plain values. Anything else would be patched as if it were code.
        switch (type) {
        case R_X86_64_64: case R_X86_64_32: case R_X86_64_32S: case R_X86_64_16: case R_X86_64_8: case R_X86_64_PC32: case R_X86_64_PC64: case R_X86_64_PLT32:
        case R_X86_64_DTPOFF32: case R_X86_64_DTPOFF64: case R_X86_64_SIZE32: case R_X86_64_SIZE64: return;
        default: lk_error(c, LE_RELOC_TYPE, s.file, a.s, sid, off, type); return;
        }
    }
    if (s.merge != NONE && eh_offset(c, s.merge, off) == NONE) return;
    if (type == R_X86_64_TLSDESC_CALL && kind == K_UNDEF) return;
    if (is_tls_call(a, type)) return;
    if (kind == K_UNDEF) { if (c.allow_undefined) kind = K_WEAK; else { atomicMin(&c.s_undef[sid], t); return; } }
    if (kind == K_DISCARD) {
        // Exception tables may still mention dropped functions; nothing reads those entries.
        if (!str_starts(sec_name(c, s), ".gcc_except_table") && s.merge == NONE) lk_error(c, LE_DISCARDED, s.file, a.s, sid, off);
        return;
    }
    const u8* p = c.blob + s.off + off;
    bool imp = kind == K_DSO, ifn = kind == K_SEC && st == STT_GNU_IFUNC, writable = s.flags & SHF_WRITE;
    bool tls = st == STT_TLS || (st == STT_SECTION && kind == K_SEC && c.sec[c.s_sec[sid]].flags & SHF_TLS);
    if (tls != is_tls_reloc(type) && type != R_X86_64_SIZE32 && type != R_X86_64_SIZE64 && type != R_X86_64_TLSLD && !(kind == K_WEAK || (kind == K_ABS && !y))) {
        lk_error(c, LE_TLS_MISMATCH, s.file, a.s, sid, off, type); return;
    }
    u32 fl = F_USED;
    bool direct = false;
    switch (type) {
    case R_X86_64_64:
        if (imp && writable) { fl |= F_SYMDYN; c.r_sym[t] = 1; break; }
        direct = true;
        if (c.pie && kind != K_ABS && kind != K_WEAK) { c.r_rel[t] = 1; if (!writable) atomicOr(&c.cnt[CN_TEXTREL], 1u); }
        break;
    case R_X86_64_32: case R_X86_64_32S: case R_X86_64_16: case R_X86_64_8:
        direct = true;
        if (c.pie && kind != K_ABS && kind != K_WEAK) lk_error(c, LE_NEED_PIC, s.file, a.s, sid, off, type);
        break;
    case R_X86_64_PC32: case R_X86_64_PC64: case R_X86_64_PC16: case R_X86_64_PC8: case R_X86_64_GOTOFF64:
        direct = true;
        if (c.pie && (kind == K_ABS || kind == K_WEAK) && !(type == R_X86_64_PC32 && off && (p[-1] == 0xe8 || p[-1] == 0xe9))) lk_error(c, LE_WEAK_PIE, s.file, a.s, sid, off, type);
        break;
    case R_X86_64_PLT32: case R_X86_64_PLTOFF64:
        if (imp || kind == K_WEAK) fl |= F_PLT; else if (ifn) fl |= F_IPLT;
        break;
    case R_X86_64_GOTPCREL: case RX_GOTPCRELX: case RX_REX_GOTPCRELX: case R_X86_64_GOT32: case R_X86_64_GOT64: case R_X86_64_GOTPCREL64: case R_X86_64_GOTPLT64:
        if (!got_relax(c, type, kind, ifn, p, add, off)) fl |= F_GOT;
        if (ifn) fl |= F_IPLT;
        break;
    case R_X86_64_GOTPC32: case R_X86_64_GOTPC64: case R_X86_64_SIZE32: case R_X86_64_SIZE64: break;
    case R_X86_64_TLSGD: case R_X86_64_TLSLD: case R_X86_64_GOTPC32_TLSDESC: case R_X86_64_TLSDESC_CALL:
        if (!tls_code_ok(type, p, off, s.size - off)) lk_error(c, LE_TLS_CODE, s.file, a.s, sid, off, type);
        if ((type == R_X86_64_TLSGD || type == R_X86_64_GOTPC32_TLSDESC) && imp) fl |= F_GOTTP;
        break;
    case R_X86_64_GOTTPOFF: if (imp || kind == K_WEAK || !gottp_relax(p, add, off)) fl |= F_GOTTP; break;
    case R_X86_64_DTPOFF32: case R_X86_64_DTPOFF64: case R_X86_64_TPOFF32: case R_X86_64_TPOFF64:
        if (imp) lk_error(c, LE_TLS_IMPORT, s.file, a.s, sid, off, type);
        break;
    default: lk_error(c, LE_RELOC_TYPE, s.file, a.s, sid, off, type); return;
    }
    if (direct) {
        if (ifn) fl |= F_IPLT;
        else if (kind == K_WEAK) fl |= F_DIRECT;
        else if (imp) {
            // The program needs a fixed address for something in a library: a stub
            // stands in for a function, and a variable is copied into the program.
            const Elf64_Sym& d = global_sym(c, c.s_def[sid]);
            if (st == STT_FUNC || st == STT_GNU_IFUNC) fl |= F_PLT | F_CANON;
            else if (!d.st_size) lk_error(c, LE_COPY_SIZE, s.file, a.s, sid, off, type);
            else fl |= F_COPY;
            if (ELF64_ST_VISIBILITY(d.st_other) == STV_PROTECTED) lk_error(c, LE_PROTECTED, s.file, a.s, sid, off, type);
        }
    }
    if ((*(volatile u32*)&c.s_flags[sid] & fl) != fl) atomicOr(&c.s_flags[sid], fl);
    if (c.r_rel[t] && !(*(volatile u32*)&c.cnt[CN_RELATIVE])) atomicOr(&c.cnt[CN_RELATIVE], 1u);
    if (c.r_sym[t] && !(*(volatile u32*)&c.cnt[CN_SYMDYN])) atomicOr(&c.cnt[CN_SYMDYN], 1u);
}
LK_KERNEL(k_undefined) { LK_THREAD; if (c.s_undef[t] != NONE) { u32 i = atomicAdd(&c.cnt[CN_UNDEF], 1u); if (i < LK_MAX_ERR) c.err[i] = LErr{0, 0, 0, t, c.s_undef[t], 0}; } }
LK_KERNEL(k_copies) {
    LK_THREAD;
    if (!(c.s_flags[t] & F_COPY)) return;
    u32 i = atomicAdd(&c.cnt[CN_COPY], 1u), d = c.s_def[t];
    if (i < c.ncopies) c.copies[i] = CopySym{t, c.in_file[d], global_sym(c, d).st_value, global_sym(c, d).st_size, 0, 0};
}
// Every other name the library has for a copied variable (environ, __environ) has to
// move along, or the program and the library would each use their own.
LK_KERNEL(k_copy_alias) {
    LK_THREAD;
    u32 g = c.in_gid[t], f = c.in_file[t];
    if (g == NONE || !c.files[f].is_dso) return;
    const Elf64_Sym& s = global_sym(c, t);
    if (s.st_shndx == SHN_UNDEF || c.dso_best[g] != t || c.live_best[g] != NONE || ELF64_ST_TYPE(s.st_info) == STT_TLS) return;
    for (u32 i = 0; i < c.ncopy_groups; i++) {
        const CopySym& y = c.copy_groups[i];
        if (y.file != f || y.value != s.st_value) continue;
        c.copy_off[g] = y.off;
        c.s_kind[g] = K_DSO; c.s_def[g] = t; c.s_type[g] = ELF64_ST_TYPE(s.st_info);
        atomicOr(&c.s_flags[g], (u32)F_COPY);
    }
}
LK_KERNEL(k_copy_alias_v) { // the same for foo@V names, which have numbers of their own
    LK_THREAD;
    u32 d = t < c.N ? c.s_def[t] : NONE;
    if (d == NONE || c.s_kind[t] != K_DSO || c.copy_off[t] != NONE || !(c.s_flags[t] & F_COPY)) return;
    for (u32 i = 0; i < c.ncopy_groups; i++) if (c.copy_groups[i].file == c.in_file[d] && c.copy_groups[i].value == global_sym(c, d).st_value) c.copy_off[t] = c.copy_groups[i].off;
}

// Columns of s_cnt / s_idx
enum : u32 { SC_GOT, SC_GOTTP, SC_PLT, SC_IPLT, SC_RELGOT, SC_SYMGOT, SC_IMP, SC_EXP };
LK_KERNEL(k_count_slots) {
    LK_THREAD;
    V8 v{};
    if (t < c.NS) {
        u32 k = c.s_kind[t], fl = c.s_flags[t];
        if (k == K_WEAK && t < c.N) {
            // A missing weak symbol can still turn up at run time, but only when no
            // instruction has its address built in; every use has to agree on it.
            if (c.dynamic && !(fl & F_DIRECT) && fl & (F_GOT | F_PLT) && !(c.gfl[t] & (G_HIDDEN | G_PROTECTED))) k = K_WEAKDYN; else fl &= ~F_PLT;
            c.s_kind[t] = k;
        }
        bool dyn = k == K_DSO || k == K_WEAKDYN, ifn = fl & F_IPLT;
        if (t < c.N && c.dynamic && (k == K_SEC || k == K_ABS || k == K_COMMON || k == K_LINKER) && !(c.gfl[t] & G_HIDDEN) &&
            (c.gfl[t] & G_DSO_REF || c.dso_best[t] != NONE || (c.export_all && k != K_LINKER))) fl |= F_EXPORT;
        c.s_flags[t] = fl;
        if (fl & F_GOT) { v.v[SC_GOT] = 1; if (dyn) v.v[SC_SYMGOT]++; else if (c.pie && k != K_ABS && k != K_WEAK) v.v[SC_RELGOT]++; }
        if (fl & F_GOTTP) { v.v[SC_GOTTP] = 1; if (dyn) v.v[SC_SYMGOT]++; }
        if (fl & F_PLT) v.v[SC_PLT] = 1;
        if (ifn) v.v[SC_IPLT] = 1;
        if (dyn && fl & (F_GOT | F_GOTTP | F_PLT | F_SYMDYN | F_CANON | F_COPY)) { if (fl & (F_CANON | F_COPY)) v.v[SC_EXP] = 1; else v.v[SC_IMP] = 1; }
        if (fl & F_EXPORT) v.v[SC_EXP] = 1;
    }
    c.s_cnt[t] = v;
}

// ---- Dynamic symbols ----
__device__ inline const char* sid_name(const LCtx& c, u32 sid) {
    // For imports the library's spelling counts: objects may say foo@V.
    if (sid < c.N) return (const char*)c.blob + c.in_name[c.s_kind[sid] == K_DSO ? c.s_def[sid] : c.rep[sid]];
    const LFile& f = c.files[c.lf[last_le(c.lf_l, c.nlive, sid - c.N)]];
    const Elf64_Sym& s = sym_at(c, f, sid - c.N - f.lbase);
    return (const char*)c.blob + f.stroff + (s.st_name < f.strsz ? s.st_name : 0);
}
__device__ inline u32 gnu_hash(const LCtx& c, u32 g) {
    u32 h = 5381; NameIt it{sid_name(c, g), nullptr};
    while (char ch = it.next()) h = h * 33 + (u8)ch;
    return h;
}
LK_KERNEL(k_export_key) {
    LK_THREAD;
    if (!c.s_cnt[t].v[SC_EXP]) { if (c.s_cnt[t].v[SC_IMP]) c.dynidx[t] = 1 + c.s_idx[t].v[SC_IMP]; return; }
    u32 i = c.s_idx[t].v[SC_EXP], h = gnu_hash(c, t);
    c.e_sid[i] = t; c.e_hash[i] = h; c.e_order[i] = i; c.e_key[i] = h % c.nbuckets;
}
LK_KERNEL(k_export_index) { LK_THREAD; c.dynidx[c.e_sid[c.e_order[t]]] = 1 + c.nimp + t; }

// Columns of t_cnt / t_idx: symbol table and string sizes
enum : u32 { TC_LOCAL, TC_GLOBAL, TC_STR, TC_DYNSTR };
__device__ inline u32 name_len(const char* p) { NameIt it{p, nullptr}; u32 l = 0; while (it.next()) l++; return l; }
LK_KERNEL(k_count_syms) {
    LK_THREAD;
    V8 v{};
    if (t < c.NS) {
        u32 k = c.s_kind[t], ty = c.s_type[t];
        const char* nm = sid_name(c, t);
        u32 len = 0;
        if (t < c.N) {
            if (k == K_SEC || k == K_ABS || k == K_COMMON || k == K_LINKER || ((k == K_DSO || k == K_WEAK || k == K_WEAKDYN) && c.s_flags[t] & ~F_EXPORT))
                v.v[c.gfl[t] & G_HIDDEN ? TC_LOCAL : TC_GLOBAL] = 1;
            if (c.dynidx[t]) v.v[TC_DYNSTR] = (len = name_len(nm)) + 1;
        } else if ((k == K_SEC || k == K_ABS) && ty != STT_SECTION && *nm && !(nm[0] == '.' && nm[1] == 'L')) v.v[TC_LOCAL] = 1;
        if (v.v[TC_LOCAL] | v.v[TC_GLOBAL]) v.v[TC_STR] = (len ? len : name_len(nm)) + 1;
    }
    c.t_cnt[t] = v;
}
LK_KERNEL(k_place_commons) {
    LK_THREAD;
    bool mine = c.s_kind[t] == K_COMMON && (c.s_type[t] == STT_TLS) == (c.cur != 0);
    c.pl[t] = Place{0, mine ? c.com_size[t] : 0, mine && c.com_align[t] ? c.com_align[t] : 1, !t};
}
LK_KERNEL(k_placed_commons) {
    LK_THREAD;
    if (c.s_kind[t] == K_COMMON && (c.s_type[t] == STT_TLS) == (c.cur != 0)) c.s_val[t] = t ? align_up(place_end(c.plo[t]), c.pl[t].a) : 0;
    if (t + 1 == n) { u64* r = (u64*)c.scan; Place e = t ? PlaceThen()(c.plo[t], c.pl[t]) : c.pl[t]; r[0] = place_end(e); r[1] = e.a; }
}

// ---- Final addresses ----
__device__ inline u64 section_address(const LCtx& c, const GSec& s, u64 off) {
    if (s.live == 2) return c.pool_addr[c.m_pool[s.merge]] + merged_offset(c, s.merge, off);
    if (s.merge != NONE) { u32 o = eh_offset(c, s.merge, off); return c.eh_addr + (o == NONE ? 0 : o); }
    return c.osec_addr[s.osec] + s.out_off + off;
}
__device__ inline u64 plt_slot(const LCtx& c, u32 sid)  { return 8ull * (GOT_RESERVED + c.ngot + c.ngottp + c.s_idx[sid].v[SC_PLT]); }
__device__ inline u64 iplt_slot(const LCtx& c, u32 sid) { return 8ull * (GOT_RESERVED + c.ngot + c.ngottp + c.nplt + c.s_idx[sid].v[SC_IPLT]); }
__device__ inline u64 got_slot(const LCtx& c, u32 sid)  { return 8ull * (GOT_RESERVED + c.s_idx[sid].v[SC_GOT]); }
__device__ inline u64 gottp_slot(const LCtx& c, u32 sid) { return 8ull * (GOT_RESERVED + c.ngot + c.s_idx[sid].v[SC_GOTTP]); }
__device__ inline u64 plt_entry(const LCtx& c, u32 sid)  { return c.plt_addr + 16ull * c.s_idx[sid].v[SC_PLT]; }
__device__ inline u64 iplt_entry(const LCtx& c, u32 sid) { return c.plt_addr + 16ull * (c.nplt + c.s_idx[sid].v[SC_IPLT]); }
// Address the program itself uses for a symbol.
__device__ inline u64 direct_address(const LCtx& c, u32 sid) { return c.s_flags[sid] & F_IPLT ? iplt_entry(c, sid) : c.s_val[sid]; }

LK_KERNEL(k_values) {
    LK_THREAD;
    switch (c.s_kind[t]) {
    case K_SEC: c.s_val[t] = section_address(c, c.sec[c.s_sec[t]], c.s_val[t]); break;
    case K_COMMON: c.s_val[t] += c.s_type[t] == STT_TLS ? c.tcommon_base : c.common_base; break;
    case K_DSO: c.s_val[t] = c.s_flags[t] & F_COPY ? c.copy_base + c.copy_off[t] : c.s_flags[t] & F_CANON ? plt_entry(c, t) : 0; break;
    default: break;
    }
}

// ---- Writing the output ----
LK_KERNEL(k_copy_count) { // over sections in output order
    LK_THREAD;
    u32 k = 0;
    if (t + 1 < n && c.sk[t] != NONE) { const GSec& s = c.sec[c.sv[t]]; if (s.type != SHT_NOBITS && s.merge == NONE) k = (u32)((s.size + COPY_CHUNK - 1) / COPY_CHUNK); }
    c.flag[t] = k;
}
__global__ void k_copy_sections(LCtx c, u32 n) { // one block per 4 KB, 16 bytes per thread
    u32 j = last_le(c.scan, n, blockIdx.x);
    const GSec& s = c.sec[c.sv[j]];
    u64 b = (u64)(blockIdx.x - c.scan[j]) * COPY_CHUNK + threadIdx.x * 16;
    if (b >= s.size) return;
    const u8* from = c.blob + s.off + b;
    u8* to = c.img + c.osec_foff[s.osec] + s.out_off + b;
    if (s.size - b >= 16) { wr<u64>(to, rd<u64>(from)); wr<u64>(to + 8, rd<u64>(from + 8)); }
    else for (u32 k = 0; k < s.size - b; k++) to[k] = from[k];
}
// .ctors runs from the last entry to the first, .init_array the other way round.
LK_KERNEL(k_flip_ctors) {
    LK_THREAD;
    const GSec& s = c.sec[t];
    if (s.live != 1 || !(s.flags & SHF_ALLOC) || !s.size) return;
    const char* nm = sec_name(c, s);
    if (!str_starts(nm, ".ctors") && !str_starts(nm, ".dtors")) return;
    if (s.nrel != s.size / 8) lk_error(c, LE_DAMAGED, s.file, t, NONE, 14);
}
__device__ inline u64 flipped(const LCtx& c, const GSec& s, u64 off) {
    if (!(s.flags & SHF_WRITE) || s.size == 8 || s.size & 7) return off;
    const char* nm = sec_name(c, s);
    return nm[0] == '.' && (nm[1] == 'c' || nm[1] == 'd') && (str_starts(nm, ".ctors") || str_starts(nm, ".dtors")) ? s.size - 8 - off : off;
}
LK_KERNEL(k_copy_pieces) {
    LK_THREAD;
    if (c.p_rep[t] != t) return;
    u32 m = c.p_m[t];
    const u8* from = c.blob + c.sec[c.m_sec[m]].off + c.p_off[t];
    u8* to = c.img + c.pool_foff[c.m_pool[m]] + c.p_out[t];
    for (u32 k = 0; k < c.p_len[t]; k++) to[k] = from[k];
}
LK_KERNEL(k_copy_eh) {
    LK_THREAD;
    const EhRec& r = c.rec[t];
    const u8* from = c.blob + c.sec[c.e_sec[r.eh]].off + r.in;
    u8* to = c.img + c.eh_foff + r.out;
    for (u32 k = 0; k < r.size; k++) to[k] = from[k];
    if (r.cie != NONE) wr<u32>(to + 4, r.out + 4 - r.cie);
}
__device__ inline Elf64_Rela* rela_dyn(const LCtx& c, u32 i) { return (Elf64_Rela*)(c.img + c.rela_foff) + i; }

LK_KERNEL(k_apply_relocs) {
    LK_THREAD;
    RelocAt a = reloc_at(c, t);
    const GSec& s = c.sec[a.s];
    const LFile& f = c.files[s.file];
    u32 type = ELF64_R_TYPE(a.r->r_info), y = ELF64_R_SYM(a.r->r_info);
    u64 off = a.r->r_offset; i64 A = a.r->r_addend;
    if (type == R_X86_64_NONE) return;
    bool alloc = s.flags & SHF_ALLOC;
    if (alloc && is_tls_call(a, type)) return;
    u32 sid = sid_of(c, f, y);
    u32 kind = c.s_kind[sid];
    u64 P, at;
    if (s.merge != NONE) {
        u32 o = eh_offset(c, s.merge, off);
        if (o == NONE) return;
        P = c.eh_addr + o; at = c.eh_foff + o;
    } else { u64 o = s.out_off + flipped(c, s, off); P = c.osec_addr[s.osec] + o; at = c.osec_foff[s.osec] + o; }
    u8* w = c.img + at;
    const u8* p = c.blob + s.off + off;
    if (kind == K_DISCARD || (!alloc && kind == K_UNDEF)) {
        // Debuggers skip address 0. In range lists 0 ends the list, so those get 1.
        const char* nm = sec_name(c, s);
        u64 v = !alloc && (str_eq(nm, ".debug_ranges") || str_eq(nm, ".debug_loc")) ? 1 : 0;
        if (reloc_size(type) == 8) wr<u64>(w, v); else if (reloc_size(type) == 4) wr<u32>(w, (u32)v);
        return;
    }
    u64 S = direct_address(c, sid);
    if (c.s_type[sid] == STT_SECTION && kind == K_SEC && c.sec[c.s_sec[sid]].live == 2) {
        // Here the addend chooses the string, and strings have moved separately.
        const Elf64_Sym& e = sym_at(c, f, y);
        S = section_address(c, c.sec[c.s_sec[sid]], e.st_value + A); A = 0;
    }
    u64 GOT = c.got_addr;
    i64 v = 0;
    auto over = [&]() { lk_error(c, LE_OVERFLOW, s.file, a.s, sid, off, type); };
    auto put32s = [&](u8* q, i64 x) { if (x != (i32)x) over(); wr<u32>(q, (u32)x); };
    switch (type) {
    case R_X86_64_64:
        v = (i64)(S + A);
        if (alloc && c.nsym_sec && c.r_sym[t + 1] != c.r_sym[t]) {
            Elf64_Rela& d = *rela_dyn(c, c.nrelative + c.r_sym[t]);
            d.r_offset = P; d.r_info = ELF64_R_INFO((u64)c.dynidx[sid], R_X86_64_64); d.r_addend = A; v = 0;
        } else if (alloc && c.nrel_sec && c.r_rel[t + 1] != c.r_rel[t]) {
            Elf64_Rela& d = *rela_dyn(c, c.r_rel[t]);
            d.r_offset = P; d.r_info = R_X86_64_RELATIVE; d.r_addend = v;
        }
        wr<u64>(w, (u64)v); return;
    case R_X86_64_32: v = (i64)(S + A); if ((u64)v >> 32) over(); wr<u32>(w, (u32)v); return;
    case R_X86_64_32S: put32s(w, (i64)(S + A)); return;
    case R_X86_64_16: v = (i64)(S + A); if (v < -32768 || v > 65535) over(); wr<u16>(w, (u16)v); return;
    case R_X86_64_8: v = (i64)(S + A); if (v < -128 || v > 255) over(); *w = (u8)v; return;
    case R_X86_64_PC16: v = (i64)(S + A - P); if (v != (int16_t)v) over(); wr<u16>(w, (u16)v); return;
    case R_X86_64_PC8: v = (i64)(S + A - P); if (v != (int8_t)v) over(); *w = (u8)v; return;
    case R_X86_64_PC64: wr<u64>(w, S + A - P); return;
    case R_X86_64_PLT32:
        if (c.s_flags[sid] & F_PLT) S = plt_entry(c, sid);
        // A call that is never made, because the symbol is missing, need not reach its target.
        if (kind == K_WEAK && !(c.s_flags[sid] & F_PLT)) { wr<u32>(w, (u32)(S + A - P)); return; }
        put32s(w, (i64)(S + A - P)); return;
    case R_X86_64_PC32:
        if (kind == K_WEAK && c.pie) { wr<u32>(w, (u32)(S + A - P)); return; }
        put32s(w, (i64)(S + A - P)); return;
    case R_X86_64_PLTOFF64: if (c.s_flags[sid] & F_PLT) S = plt_entry(c, sid); wr<u64>(w, S + A - GOT); return;
    case R_X86_64_GOTOFF64: wr<u64>(w, S + A - GOT); return;
    case R_X86_64_GOTPC32: put32s(w, (i64)(GOT + A - P)); return;
    case R_X86_64_GOTPC64: wr<u64>(w, GOT + A - P); return;
    case R_X86_64_GOT32: put32s(w, (i64)(got_slot(c, sid) + A)); return;
    case R_X86_64_GOT64: case R_X86_64_GOTPLT64: wr<u64>(w, got_slot(c, sid) + A); return;
    case R_X86_64_GOTPCREL64: wr<u64>(w, GOT + got_slot(c, sid) + A - P); return;
    case R_X86_64_GOTPCREL: case RX_GOTPCRELX: case RX_REX_GOTPCRELX: {
        bool ifn = kind == K_SEC && c.s_type[sid] == STT_GNU_IFUNC;
        u32 rx = alloc ? got_relax(c, type, kind, ifn, p, A, off) : 0;
        if (rx == 1) { w[-2] = 0x8d; put32s(w, (i64)(S + A - P)); }
        else if (rx == 2) { w[-2] = 0x67; w[-1] = 0xe8; put32s(w, (i64)(S + A - P)); }
        else if (rx == 3) { w[-2] = 0xe9; w[3] = 0x90; put32s(w - 1, (i64)(S + A - P + 1)); }
        else put32s(w, (i64)(GOT + got_slot(c, sid) + A - P));
        return;
    }
    case R_X86_64_SIZE32: put32s(w, (i64)(symbol_size(c, sid) + A)); return;
    case R_X86_64_SIZE64: wr<u64>(w, symbol_size(c, sid) + A); return;
    case R_X86_64_TPOFF32: put32s(w, (i64)(S + A - c.tp)); return;
    case R_X86_64_TPOFF64: wr<u64>(w, S + A - c.tp); return;
    // In code these offsets belong to a TLSLD sequence, whose base becomes the thread pointer.
    case R_X86_64_DTPOFF32: put32s(w, (i64)(S + A - (alloc ? c.tp : c.tls_start))); return;
    case R_X86_64_DTPOFF64: wr<u64>(w, S + A - (alloc ? c.tp : c.tls_start)); return;
    case R_X86_64_GOTTPOFF:
        if (c.s_flags[sid] & F_GOTTP && (kind == K_DSO || kind == K_WEAK || kind == K_WEAKDYN || !gottp_relax(p, A, off))) put32s(w, (i64)(GOT + gottp_slot(c, sid) + A - P));
        else { // mov/add x@gottpoff(%rip), reg -> mov/add $x@tpoff, reg
            u8 reg = p[-1] >> 3 & 7;
            w[-3] = p[-3] == 0x4c ? 0x49 : 0x48; w[-2] = p[-2] == 0x8b ? 0xc7 : 0x81; w[-1] = 0xc0 | reg;
            put32s(w, (i64)(S + A + 4 - c.tp));
        }
        return;
    case R_X86_64_TLSGD: {
        const bool le = kind != K_DSO;
        // mov %fs:0, %rax; then lea x@tpoff(%rax), %rax or add x@gottpoff(%rip), %rax
        const u8 code[12] = {0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0, 0x48, (u8)(le ? 0x8d : 0x03), (u8)(le ? 0x80 : 0x05)};
        for (u32 k = 0; k < 12; k++) w[(i32)k - 4] = code[k];
        put32s(w + 8, le ? (i64)(S + A + 4 - c.tp) : (i64)(GOT + gottp_slot(c, sid) + A - (P + 8)));
        return;
    }
    case R_X86_64_TLSLD: { // mov %fs:0, %rax, padded with prefixes
        u32 pad = p[4] == 0xe8 ? 3 : 4;
        for (u32 k = 0; k < pad; k++) w[(i32)k - 3] = 0x66;
        const u8 code[9] = {0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0};
        for (u32 k = 0; k < 9; k++) w[(i32)(pad + k) - 3] = code[k];
        return;
    }
    case R_X86_64_GOTPC32_TLSDESC:
        if (kind != K_DSO) { // lea x@tlsdesc(%rip), reg -> mov $x@tpoff, reg
            w[-3] = p[-3] == 0x4c ? 0x49 : 0x48; w[-2] = 0xc7; w[-1] = 0xc0 | (p[-1] >> 3 & 7);
            put32s(w, (i64)(S + A + 4 - c.tp));
        } else { w[-2] = 0x8b; put32s(w, (i64)(GOT + gottp_slot(c, sid) + A - P)); }
        return;
    case R_X86_64_TLSDESC_CALL: w[0] = 0x66; w[1] = 0x90; return;
    default: lk_error(c, LE_RELOC_TYPE, s.file, a.s, sid, off, type);
    }
}

LK_KERNEL(k_write_slots) { // GOT, PLT and the dynamic relocations for them
    LK_THREAD;
    u32 fl = c.s_flags[t], kind = c.s_kind[t];
    if (!(fl & (F_GOT | F_GOTTP | F_PLT | F_IPLT))) return;
    u8* got = c.img + c.got_foff;
    bool dyn = kind == K_DSO || kind == K_WEAKDYN;
    u32 sym_at = c.nrelative + c.nsym_sec + c.s_idx[t].v[SC_SYMGOT];
    if (fl & F_GOT) {
        u64 o = got_slot(c, t), v = dyn ? 0 : direct_address(c, t);
        *(u64*)(got + o) = v;
        if (dyn) *rela_dyn(c, sym_at++) = Elf64_Rela{c.got_addr + o, ELF64_R_INFO((u64)c.dynidx[t], R_X86_64_GLOB_DAT), 0};
        else if (c.s_cnt[t].v[SC_RELGOT]) *rela_dyn(c, c.nrel_sec + c.s_idx[t].v[SC_RELGOT]) = Elf64_Rela{c.got_addr + o, R_X86_64_RELATIVE, (i64)v};
    }
    if (fl & F_GOTTP) {
        u64 o = gottp_slot(c, t);
        *(u64*)(got + o) = dyn || kind == K_WEAK ? 0 : c.s_val[t] - c.tp;
        if (dyn) *rela_dyn(c, sym_at++) = Elf64_Rela{c.got_addr + o, ELF64_R_INFO((u64)c.dynidx[t], R_X86_64_TPOFF64), 0};
    }
    Elf64_Rela* rp = (Elf64_Rela*)(c.img + c.relaplt_foff);
    auto stub = [&](u64 entry, u64 slot) { // endbr64; jmp *slot(%rip); nopw 0(%rax,%rax)
        u8* q = c.img + c.plt_foff + (entry - c.plt_addr);
        const u8 code[16] = {0xf3, 0x0f, 0x1e, 0xfa, 0xff, 0x25, 0, 0, 0, 0, 0x66, 0x0f, 0x1f, 0x44, 0, 0};
        for (u32 k = 0; k < 16; k++) q[k] = code[k];
        wr<u32>(q + 6, (u32)(slot - (entry + 10)));
    };
    if (fl & F_PLT) {
        u64 o = plt_slot(c, t);
        stub(plt_entry(c, t), c.got_addr + o);
        rp[c.s_idx[t].v[SC_PLT]] = Elf64_Rela{c.got_addr + o, ELF64_R_INFO((u64)c.dynidx[t], R_X86_64_JUMP_SLOT), 0};
    }
    if (fl & F_IPLT) {
        u64 o = iplt_slot(c, t);
        stub(iplt_entry(c, t), c.got_addr + o);
        *(u64*)(got + o) = c.s_val[t];
        rp[c.nplt + c.s_idx[t].v[SC_IPLT]] = Elf64_Rela{c.got_addr + o, R_X86_64_IRELATIVE, (i64)c.s_val[t]};
    }
}
LK_KERNEL(k_write_copies) {
    LK_THREAD;
    const CopySym& y = c.copy_groups[t];
    *rela_dyn(c, c.nrelative + c.nsym_sec + c.nsym_got + t) = Elf64_Rela{c.copy_base + y.off, ELF64_R_INFO((u64)c.dynidx[y.rep], R_X86_64_COPY), 0};
}
__device__ inline Elf64_Sym output_symbol(const LCtx& c, u32 t) {
    Elf64_Sym o{};
    u32 k = c.s_kind[t], ty = c.s_type[t];
    u32 bind = t < c.N ? STB_GLOBAL : STB_LOCAL;
    if (t < c.N && c.s_def[t] != NONE && ELF64_ST_BIND(global_sym(c, c.s_def[t]).st_info) != STB_LOCAL) bind = ELF64_ST_BIND(global_sym(c, c.s_def[t]).st_info);
    if (k == K_WEAK || k == K_WEAKDYN || (k == K_DSO && !(c.gfl[t] & G_UNDEF) && !(c.s_flags[t] & F_COPY))) bind = STB_WEAK;
    else if (k == K_DSO && !(c.s_flags[t] & F_COPY)) bind = STB_GLOBAL;
    if (k == K_DSO && ty == STT_GNU_IFUNC) ty = STT_FUNC;
    o.st_value = c.s_val[t]; o.st_size = k == K_LINKER ? 0 : symbol_size(c, t);
    if (ty == STT_TLS && (k == K_SEC || k == K_COMMON)) o.st_value -= c.tls_start;
    if (k == K_DSO && !(c.s_flags[t] & F_COPY)) o.st_size = 0;
    o.st_shndx = k == K_SEC ? c.osec_shndx[c.sec[c.s_sec[t]].osec] : k == K_ABS ? SHN_ABS : k == K_LINKER ? c.s_sec[t] :
                 k == K_COMMON ? (ty == STT_TLS ? c.tbss_shndx : c.bss_shndx) : k == K_DSO && c.s_flags[t] & F_COPY ? c.bss_shndx : SHN_UNDEF;
    if (t < c.N && c.gfl[t] & G_PROTECTED && k != K_DSO) o.st_other = STV_PROTECTED;
    // Once other files can see the address of the stub, it has to look like the function.
    if (ty == STT_GNU_IFUNC && k == K_SEC && c.s_flags[t] & F_IPLT && c.s_flags[t] & F_EXPORT) { ty = STT_FUNC; o.st_value = iplt_entry(c, t); }
    o.st_info = ELF64_ST_INFO(bind, ty);
    return o;
}
LK_KERNEL(k_write_syms) {
    LK_THREAD;
    V8 k = c.t_cnt[t], i = c.t_idx[t];
    if (!(k.v[TC_LOCAL] | k.v[TC_GLOBAL] | k.v[TC_DYNSTR])) return;
    const char* nm = sid_name(c, t);
    Elf64_Sym o = output_symbol(c, t);
    if (k.v[TC_DYNSTR]) {
        Elf64_Sym d = o;
        d.st_name = 1 + i.v[TC_DYNSTR];
        char* q = (char*)c.img + c.dynstr_foff + d.st_name;
        for (u32 j = 0; j + 1 < k.v[TC_DYNSTR]; j++) q[j] = nm[j];
        ((Elf64_Sym*)(c.img + c.dynsym_foff))[c.dynidx[t]] = d;
        u16 ver = VER_NDX_GLOBAL;
        if (c.s_kind[t] == K_DSO) {
            const LFile& f = c.files[c.in_file[c.s_def[t]]];
            u32 v = f.versym ? rd<u16>(c.blob + f.versym + 2 * (f.nlocal + c.s_def[t] - f.gbase)) & 0x7fff : 1;
            if (v >= 2 && v < f.nver) ver = c.ver_map[f.verbase + v];
        }
        ((u16*)(c.img + c.versym_foff))[c.dynidx[t]] = ver;
    }
    if (c.symtab_foff && k.v[TC_LOCAL] | k.v[TC_GLOBAL]) {
        o.st_name = 1 + i.v[TC_STR];
        if (k.v[TC_LOCAL]) o.st_info = ELF64_ST_INFO(STB_LOCAL, ELF64_ST_TYPE(o.st_info));
        char* q = (char*)c.img + c.strtab_foff + o.st_name;
        for (u32 j = 0; j + 1 < k.v[TC_STR]; j++) q[j] = nm[j];
        ((Elf64_Sym*)(c.img + c.symtab_foff))[1 + (k.v[TC_LOCAL] ? i.v[TC_LOCAL] : c.nlocalsym + i.v[TC_GLOBAL])] = o;
    }
}
// Marks the library versions that imported symbols use.
LK_KERNEL(k_versions) {
    LK_THREAD;
    if (c.s_kind[t] != K_DSO || !(c.s_cnt[t].v[SC_IMP] | c.s_cnt[t].v[SC_EXP])) return;
    const LFile& f = c.files[c.in_file[c.s_def[t]]];
    if (!f.versym) return;
    u32 v = rd<u16>(c.blob + f.versym + 2 * (f.nlocal + c.s_def[t] - f.gbase)) & 0x7fff;
    if (v >= 2 && v < f.nver) c.flag[f.verbase + v] = 1;
}
LK_KERNEL(k_write_hash) { // .gnu.hash: header, bloom filter, buckets, chains
    LK_THREAD;
    u8* o = c.img + c.hash_foff;
    u64* bloom = (u64*)(o + 16);
    u32* bucket = (u32*)(bloom + c.bloom_words);
    u32* chain = bucket + c.nbuckets;
    u32 h = c.e_hash[c.e_order[t]], b = h % c.nbuckets;
    atomicOr((unsigned long long*)&bloom[h / 64 % c.bloom_words], 1ull << h % 64 | 1ull << (h >> 26) % 64);
    bool first = !t || c.e_hash[c.e_order[t - 1]] % c.nbuckets != b, last = t + 1 == n || c.e_hash[c.e_order[t + 1]] % c.nbuckets != b;
    if (first) bucket[b] = 1 + c.nimp + t;
    chain[t] = (h & ~1u) | last;
}
LK_KERNEL(k_eh_table) { // address of each function's record, for the sorted table in .eh_frame_hdr
    LK_THREAD;
    const EhRec& r = c.rec[t];
    c.h_key[t] = NONE; c.h_val[t] = r.out;
    if (r.cie == NONE) return;
    const u8* p = c.img + c.eh_foff + r.out + 8;
    u64 at = c.eh_addr + r.out + 8, v;
    switch (r.enc) {
    case 0x1b: v = at + (i64)rd<i32>(p); break; // pcrel, 4 bytes: what gcc emits
    case 0x1c: v = at + rd<u64>(p); break; // pcrel, 8 bytes
    case 0x00: case 0x04: case 0x0c: v = rd<u64>(p); break;
    case 0x03: case 0x0b: v = rd<u32>(p); break;
    default: atomicOr(&c.cnt[CN_UNDEF], 1u); return;
    }
    c.h_key[t] = (u32)(v - c.img_base);
}
LK_KERNEL(k_write_eh_table) {
    LK_THREAD;
    i32* e = (i32*)(c.img + c.ehhdr_foff + 12) + 2 * t;
    e[0] = (i32)(c.img_base + c.h_key[t] - c.ehhdr_addr); e[1] = (i32)(c.eh_addr + c.h_val[t] - c.ehhdr_addr);
}
LK_KERNEL(k_build_id) { // sums of mixed per-kilobyte hashes, so threads can finish in any order
    LK_THREAD;
    const u64* p = (const u64*)c.img + 128ull * t;
    u64 m = (c.img_size + 7) / 8 - 128ull * t;
    u64 h = mix64(t + 1), g = ~h;
    for (u32 k = 0; k < 128 && k < m; k++) { h = (h ^ p[k]) * 0x9e3779b97f4a7c15ull; h ^= h >> 29; g = (g + p[k]) * 0xc2b2ae3d27d4eb4full; g ^= g >> 31; }
    unsigned long long* o = (unsigned long long*)c.scan;
    atomicAdd(&o[0], (unsigned long long)mix64(h)); atomicAdd(&o[1], (unsigned long long)mix64(g)); atomicAdd(&o[2], (unsigned long long)mix64(h ^ g));
}
