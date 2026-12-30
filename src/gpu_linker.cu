// Linker for x86-64 Linux programs. Kernels are in gpu_linker.cuh, input files and
// options in host_link_inputs.hpp. This file runs the steps in order and does the
// small sequential parts: ordering the output sections, assigning segments, and
// writing headers.
#include "gpu_linker.cuh"
#include "gpu_linker.hpp"
#include "host_inflate.hpp"
#include "host_link_inputs.hpp"
#include <atomic>
#include <chrono>
#include <map>
#include <stdarg.h>
#include <thread>

#ifdef cudaError_t // compat/cuda_runtime.h is in use, and does not map this one
#define cudaGetLastError hipGetLastError
#endif

static void lk_check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw LinkError(std::string("GPU error in ") + what + ": " + cudaGetErrorString(e));
}
#define LK_CHECK(call) lk_check((call), #call)

static std::string fmt(const char* f, ...) {
    char b[2048]; va_list a; va_start(a, f); vsnprintf(b, sizeof b, f, a); va_end(a);
    return b;
}

// ============================================================
// Memory that outlives one link
// ============================================================
static constexpr size_t STAGE_BYTES = 16u << 20;   // pinned; two of them, so one can fill while the other copies
static constexpr size_t CACHE_BYTES = 64u << 20;   // system libraries kept in VRAM
static constexpr size_t KEEP_BYTES  = 512u << 20;  // most memory of each kind kept between links

struct LinkPool {
    struct Chunk { u8* p; size_t cap, used; };
    std::vector<Chunk> chunks;
    u8* blob = nullptr; size_t blob_cap = 0;
    size_t cached_end = 64;                        // offset 0 means "absent", so nothing starts there
    std::map<std::string, std::unordered_map<size_t, u32>> cached; // file identity -> file offset -> blob offset
    u8* stage[2] = {nullptr, nullptr}; size_t stage_cap = 0;

    void* get(size_t bytes) {
        bytes = align_up(std::max<size_t>(bytes, 1), 256);
        for (auto& k : chunks) if (k.cap - k.used >= bytes) { void* r = k.p + k.used; k.used += bytes; return r; }
        Chunk k{nullptr, std::max<size_t>(bytes, 32u << 20), bytes};
        cudaError_t e = cudaMalloc(&k.p, k.cap);
        if (e != cudaSuccess) throw LinkError(fmt("out of GPU memory: %zu MB more needed", k.cap >> 20));
        chunks.push_back(k);
        return k.p;
    }
    // One chunk of the right size serves the next link without searching.
    void reset() {
        if (blob_cap > KEEP_BYTES) { cudaFree(blob); blob = nullptr; blob_cap = 0; cached.clear(); cached_end = 64; }
        size_t total = 0;
        for (auto& k : chunks) { total += k.used; k.used = 0; }
        if (chunks.size() <= 1 && total <= KEEP_BYTES) return;
        for (auto& k : chunks) cudaFree(k.p);
        chunks.clear();
        if (total > KEEP_BYTES) return;
        Chunk k{nullptr, align_up(total + total / 4, 1u << 20), 0};
        if (cudaMalloc(&k.p, k.cap) == cudaSuccess) chunks.push_back(k);
    }
    void need_stage(size_t want) {
        want = std::min(align_up(want, 1u << 20), STAGE_BYTES);
        if (want <= stage_cap) return;
        for (auto& s : stage) { if (s) cudaFreeHost(s); s = nullptr; }
        stage_cap = 0;
        for (auto& s : stage) LK_CHECK(cudaMallocHost(&s, want));
        stage_cap = want;
    }
    void need_blob(size_t want, size_t keep) { // the first `keep` bytes survive
        if (want <= blob_cap) return;
        size_t cap = align_up(want + want / 8, 1u << 20);
        u8* n = nullptr;
        if (cudaMalloc(&n, cap) != cudaSuccess) throw LinkError(fmt("out of GPU memory: the input files need %zu MB", cap >> 20));
        if (blob) { LK_CHECK(cudaMemcpy(n, blob, keep, cudaMemcpyDeviceToDevice)); cudaFree(blob); }
        blob = n; blob_cap = cap;
    }
    void release() {
        cudaDeviceSynchronize();
        for (auto& k : chunks) cudaFree(k.p);
        chunks.clear();
        if (blob) cudaFree(blob);
        blob = nullptr; blob_cap = 0; cached.clear(); cached_end = 64;
        for (auto& s : stage) { if (s) cudaFreeHost(s); s = nullptr; }
        stage_cap = 0;
    }
};
static LinkPool g_pool;
void gpu_link_release_pool() { g_pool.release(); }

// ============================================================
// One link
// ============================================================
struct OutSec {
    std::string name; int rank; u32 type; u64 flags; u32 align; u64 size, entsize;
    u64 addr = 0, off = 0; u32 slot = NONE, first = NONE; std::string link; u32 info = 0, shndx = 0;
    bool nobits() const { return type == SHT_NOBITS; }
    bool alloc() const { return flags & SHF_ALLOC; }
    bool tls() const { return flags & SHF_TLS; }
};
// Order in the file. Each group of ten has its own memory permissions.
enum Rank { RK_INTERP = 10, RK_NOTE, RK_HASH, RK_DYNSYM, RK_DYNSTR, RK_VERSYM, RK_VERNEED, RK_RELA, RK_RELAPLT,
            RK_INIT = 20, RK_PLT, RK_TEXT, RK_FINI, RK_EXEC, RK_RODATA = 30, RK_RO, RK_EHHDR, RK_EH,
            RK_TDATA = 40, RK_TBSS, RK_PREINIT, RK_INITARR, RK_FINIARR, RK_RELRO, RK_DYNAMIC, RK_GOT,
            RK_DATA = 50, RK_RW, RK_BSS, RK_NOBITS, RK_DEBUG = 60, RK_SYMTAB, RK_STRTAB, RK_SHSTRTAB };

class GpuLink {
    LinkInputs& in;
    LinkConfig& cfg;
    LCtx c{};
    std::vector<LFile> files;
    std::vector<u32> h_round; std::vector<u8> h_needed;
    std::vector<u32> h_verstr, live;
    std::vector<OutSec> os;
    std::vector<QSym> qs; std::vector<std::string> qname;
    std::map<std::string, u32> qindex;
    size_t strings_at = 0, strings_used = 0;       // room for names behind the input files
    static constexpr size_t STRINGS_BYTES = 256u << 10;
    std::vector<std::pair<std::string, double>> times;
    std::chrono::steady_clock::time_point last;

    template <typename T> T* dev(size_t n) { return (T*)g_pool.get(n * sizeof(T)); }
    template <typename T> T* dev_fill(size_t n, int byte) { T* p = dev<T>(n); if (n) LK_CHECK(cudaMemsetAsync(p, byte, n * sizeof(T))); return p; }
    template <typename T> T* upload(const std::vector<T>& v, size_t room = 0) {
        T* p = dev<T>(std::max(room, v.size()));
        if (!v.empty()) LK_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        return p;
    }
    template <typename T> std::vector<T> download(const T* p, size_t n) {
        std::vector<T> v(n);
        if (n) LK_CHECK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return v;
    }
    template <typename K> void run(K kernel, u64 n) {
        if (!n) return;
        if (n >> 32) throw LinkError("too many items for one step: the input is too large");
        kernel<<<(u32)((n + LK_BLOCK - 1) / LK_BLOCK), LK_BLOCK>>>(c, (u32)n);
        LK_CHECK(cudaGetLastError());
    }
    template <typename T> void scan(T* from, T* to, size_t n) {
        if (n >> 31) throw LinkError("too many items for one step: the input is too large");
        size_t tb = 0;
        LK_CHECK(lk_scan(nullptr, tb, from, to, n));
        LK_CHECK(lk_scan(g_pool.get(tb), tb, from, to, n));
    }
    // Stable, so equal keys stay in command line order.
    void sort(u32*& keys, u32*& vals, size_t n) {
        u32 *k2 = dev<u32>(n), *v2 = dev<u32>(n);
        size_t tb = 0;
        LK_CHECK(lk_sort(nullptr, tb, keys, k2, vals, v2, n));
        LK_CHECK(lk_sort(g_pool.get(tb), tb, keys, k2, vals, v2, n));
        keys = k2; vals = v2;
    }
    std::vector<u32> counts() {
        std::vector<u32> v = download(c.cnt, CN_COUNT);
        if (v[CN_ERR]) report(v[CN_ERR]);
        return v;
    }
    void zero_count(u32 k) { LK_CHECK(cudaMemsetAsync(c.cnt + k, 0, 4)); }
    void step(const char* name) {
        if (!cfg.profile) return;
        cudaDeviceSynchronize();
        auto t = std::chrono::steady_clock::now();
        times.push_back({name, std::chrono::duration<double, std::milli>(t - last).count()});
        last = t;
    }

    // ---- Messages ----
    std::string device_string(u32 off) {
        std::string s;
        for (char b[256];; off += sizeof b) {
            size_t n = std::min(sizeof b, g_pool.blob_cap - off);
            LK_CHECK(cudaMemcpy(b, g_pool.blob + off, n, cudaMemcpyDeviceToHost));
            size_t l = strnlen(b, n);
            s.append(b, l);
            if (l < sizeof b || s.size() > 1000) return s;
        }
    }
    std::string symbol_name(u32 sid) {
        if (sid == NONE) return "?";
        if (sid < c.N) {
            u32 i = download(c.rep + sid, 1)[0];
            if (i >= c.G) i -= c.G;
            return device_string(download(c.in_name + i, 1)[0]);
        }
        for (size_t k = live.size(); k--;) {
            const LFile& f = files[live[k]];
            if (f.lbase > sid - c.N) continue;
            const Elf64_Sym* s = (const Elf64_Sym*)(in.inputs[live[k]].data + (f.symoff - f.off)) + (sid - c.N - f.lbase);
            if (ELF64_ST_TYPE(s->st_info) == STT_SECTION) return section_name(live[k], s->st_shndx);
            return (const char*)in.inputs[live[k]].data + (f.stroff - f.off) + s->st_name;
        }
        return "?";
    }
    const char* section_name_at(u32 file, u32 i) const {
        const LFile& f = files[file];
        const u8* d = in.inputs[file].data;
        return (const char*)d + (f.shstr - f.off) + ((const Elf64_Shdr*)(d + (f.shoff - f.off)))[i].sh_name;
    }
    std::string section_name(u32 file, u32 i) {
        const LFile& f = files[file];
        if (i >= f.shnum) return "?";
        const Elf64_Shdr* sh = (const Elf64_Shdr*)(in.inputs[file].data + (f.shoff - f.off)) + i;
        return (const char*)in.inputs[file].data + (f.shstr - f.off) + sh->sh_name;
    }
    std::string place(const LErr& e) {
        std::string s = e.file == NONE ? "" : in.inputs[e.file].display();
        if (e.sec != NONE && !live.empty()) s += ":(" + section_name(e.file, e.sec - files[e.file].sbase) + fmt("+0x%llx)", (unsigned long long)e.a);
        return s;
    }
    static std::string reloc_name(u64 t) {
        static const char* const n[] = {"NONE", "64", "PC32", "GOT32", "PLT32", "COPY", "GLOB_DAT", "JUMP_SLOT", "RELATIVE", "GOTPCREL", "32", "32S", "16", "PC16", "8", "PC8",
            "DTPMOD64", "DTPOFF64", "TPOFF64", "TLSGD", "TLSLD", "DTPOFF32", "GOTTPOFF", "TPOFF32", "PC64", "GOTOFF64", "GOTPC32", "GOT64", "GOTPCREL64", "GOTPC64", "GOTPLT64",
            "PLTOFF64", "SIZE32", "SIZE64", "GOTPC32_TLSDESC", "TLSDESC_CALL", "TLSDESC", "IRELATIVE", "RELATIVE64", "39", "40", "GOTPCRELX", "REX_GOTPCRELX",
            "CODE_4_GOTPCRELX", "CODE_4_GOTTPOFF", "CODE_4_GOTPC32_TLSDESC"};
        return t < sizeof n / sizeof *n ? std::string("R_X86_64_") + n[t] : "relocation type " + std::to_string(t);
    }
    [[noreturn]] void report(u32 total) {
        std::vector<LErr> e = download(c.err, std::min(total, LK_MAX_ERR));
        std::sort(e.begin(), e.end(), [](const LErr& a, const LErr& b) { return std::tie(a.code, a.file, a.sec, a.a, a.sid) < std::tie(b.code, b.file, b.sec, b.a, b.sid); });
        std::string m;
        for (size_t i = 0; i < e.size() && i < 10; i++) {
            const LErr& x = e[i];
            auto sym = [&]() { return "`" + symbol_name(x.sid) + "'"; };
            std::string at = place(x), r = reloc_name(x.b);
            if (i) m += "\n";
            switch (x.code) {
            case LE_NOT_X86: m += at + ": not an x86-64 object file"; break;
            case LE_NOT_REL: m += at + ": not a relocatable object file"; break;
            case LE_DAMAGED: m += at + fmt(": damaged object file (check %llu)", (unsigned long long)x.a); break;
            case LE_REL_SECTION: m += at + ": relocations without addends (SHT_REL) are not supported"; break;
            case LE_TWO_RELA: m += at + ": two relocation sections for one section are not supported"; break;
            case LE_SECTION_TYPE: m += at + fmt(": section type 0x%llx is not supported", (unsigned long long)x.a); break;
            case LE_COMPRESSED_ALLOC: m += at + ": compressed program sections are not supported"; break;
            case LE_LTO: m += at + ": was compiled with -flto and contains no machine code; compile it without -flto"; break;
            case LE_MULTIPLE: m += at + ": multiple definition of " + sym() + "; first defined in " + in.inputs[x.a].display(); break;
            case LE_HASH: m += "two names have the same 64-bit hash: " + sym(); break;
            case LE_RELOC_TYPE: m += at + ": " + r + " against " + sym() + " is not supported"; break;
            case LE_NEED_PIC: m += at + ": " + r + " against " + sym() + " cannot be used in a position-independent program; compile with -fPIE or link with -no-pie"; break;
            case LE_OVERFLOW: m += at + ": " + r + " against " + sym() + " does not reach its target"; break;
            case LE_DISCARDED: m += at + ": refers to " + sym() + ", which is in a section of a duplicate group that was dropped"; break;
            case LE_TLS_MISMATCH: m += at + ": " + r + " does not fit " + sym() + ": one side treats it as thread-local and the other does not"; break;
            case LE_TLS_IMPORT: m += at + ": " + r + " against " + sym() + ", a thread-local variable of a shared library; compile with -fPIE"; break;
            case LE_TLS_CODE: m += at + ": " + r + " against " + sym() + " is in an instruction sequence that is not supported"; break;
            case LE_COPY_SIZE: m += at + ": " + r + " needs a copy of " + sym() + ", but the shared library does not give its size; compile with -fPIE"; break;
            case LE_PROTECTED: m += at + ": " + r + " needs a fixed address for " + sym() + ", which is protected in its shared library; compile with -fPIE"; break;
            case LE_WX: m += at + ": sections that are both writable and executable are not supported"; break;
            case LE_EH_FRAME: m += at + ": damaged .eh_frame"; break;
            case LE_OSEC_NAMES: m += at + ": too many different section names"; break;
            case LE_WEAK_PIE: m += at + ": " + r + " against " + sym() + ", which has a fixed value or is undefined, cannot be used in a position-independent program"; break;
            case LE_TOO_BIG: m += at + ": section too large"; break;
            default: m += at + fmt(": error %u", x.code);
            }
        }
        if (total > 10) m += fmt("\n(and %u more errors)", total - 10);
        throw LinkError(m);
    }

    // ---- 1. Copy the input files to the GPU ----
    struct Piece { const u8* src; size_t size; size_t dst; };
    static bool cacheable(const std::string& p) { return p.compare(0, 5, "/usr/") == 0 || p.compare(0, 4, "/lib") == 0; }

    void send(const std::vector<Piece>& pieces, size_t from, size_t to) {
        if (to <= from) return;
        g_pool.need_stage(to - from);
        size_t first = 0; int turn = 0;
        cudaEvent_t done[2]; bool used[2] = {false, false};
        for (auto& e : done) LK_CHECK(cudaEventCreate(&e));
        for (size_t at = from; at < to; at += g_pool.stage_cap, turn ^= 1) {
            size_t end = std::min(to, at + g_pool.stage_cap);
            u8* st = g_pool.stage[turn];
            if (used[turn]) LK_CHECK(cudaEventSynchronize(done[turn]));
            while (first < pieces.size() && pieces[first].dst + pieces[first].size <= at) first++;
            auto fill = [&](size_t lo, size_t hi) {
                for (size_t i = first; i < pieces.size() && pieces[i].dst < hi; i++) {
                    size_t a = std::max(lo, pieces[i].dst), b = std::min(hi, pieces[i].dst + pieces[i].size);
                    if (a < b) memcpy(st + (a - at), pieces[i].src + (a - pieces[i].dst), b - a);
                }
            };
            // Copying out of the page cache is slower than PCIe, so large inputs use a few cores.
            size_t len = end - at, parts = len > (4u << 20) ? 4 : 1;
            std::vector<std::thread> th;
            for (size_t k = 1; k < parts; k++) th.emplace_back(fill, at + len * k / parts, at + len * (k + 1) / parts);
            fill(at, at + len / parts);
            for (auto& x : th) x.join();
            LK_CHECK(cudaMemcpyAsync(g_pool.blob + at, st, len, cudaMemcpyHostToDevice));
            LK_CHECK(cudaEventRecord(done[turn]));
            used[turn] = true;
        }
        // The buffers are used again for the output.
        for (int k = 0; k < 2; k++) { if (used[k]) LK_CHECK(cudaEventSynchronize(done[k])); cudaEventDestroy(done[k]); }
    }

    void load_files() {
        std::vector<Piece> keep, once;
        std::string id; const MappedFile* id_of = nullptr;
        size_t k_end = g_pool.cached_end, o_end = 0; // o_end is relative until the cache's size is known
        std::vector<std::pair<u32*, size_t>> fix;
        auto put = [&](const LinkInput& x, const u8* src, size_t size, u32* where) {
            if (x.map && cacheable(x.map->path) && x.map->size <= CACHE_BYTES) {
                if (id_of != x.map) {
                    id_of = x.map;
                    const struct stat& s = x.map->st;
                    id = fmt("%llu:%llu:%lld.%ld:%lld", (unsigned long long)s.st_dev, (unsigned long long)s.st_ino, (long long)s.st_mtim.tv_sec, s.st_mtim.tv_nsec, (long long)s.st_size);
                }
                auto& m = g_pool.cached[id];
                auto it = m.find((size_t)(src - x.map->data));
                if (it != m.end()) { *where = it->second; return; }
                if (k_end + size + 16 <= CACHE_BYTES) {
                    *where = (u32)k_end; m[(size_t)(src - x.map->data)] = (u32)k_end;
                    keep.push_back({src, size, k_end}); k_end = align_up(k_end + size, 16);
                    return;
                }
            }
            fix.push_back({where, o_end}); once.push_back({src, size, o_end}); o_end = align_up(o_end + size, 16);
        };
        files.assign(in.inputs.size(), LFile{});
        h_verstr.assign(1, 0);
        for (size_t i = 0; i < files.size(); i++) {
            LinkInput& x = in.inputs[i]; LFile& f = files[i];
            if (!x.is_dso) { f.size = x.size; f.lazy = x.lazy; put(x, x.data, x.size, &f.off); continue; }
            f.is_dso = 1; f.closed = x.closed; f.as_needed = x.as_needed; f.nsym = x.n_dynsym; f.nlocal = x.dynsym_locals; f.strsz = x.dynstr_size;
            put(x, x.dynsym, (size_t)x.n_dynsym * 24, &f.symoff);
            put(x, x.dynstr, x.dynstr_size, &f.stroff);
            if (x.versym) put(x, x.versym, (size_t)x.n_dynsym * 2, &f.versym);
        }
        size_t cached_from = g_pool.cached_end, base = align_up(k_end, 4096);
        strings_at = base + o_end;
        if ((strings_at + STRINGS_BYTES) >> 32) throw LinkError("the input files are larger than 4 GB");
        // Until the copy has worked, the new cache entries describe nothing.
        try {
            g_pool.need_blob(strings_at + STRINGS_BYTES + 64, g_pool.cached_end);
            for (auto& p : once) p.dst += base;
            for (auto& p : fix) *p.first = (u32)(p.second + base);
            send(keep, cached_from, k_end);
            send(once, base, strings_at);
        } catch (...) { g_pool.cached.clear(); g_pool.cached_end = 64; throw; }
        g_pool.cached_end = k_end;
        c.blob = g_pool.blob;
        for (size_t i = 0; i < files.size(); i++) {
            const LinkInput& x = in.inputs[i];
            if (!x.is_dso) continue;
            files[i].verbase = (u32)h_verstr.size(); files[i].nver = (u32)x.ver_names.size();
            for (u32 v : x.ver_names) h_verstr.push_back(v ? files[i].stroff + v : 0);
        }
    }
    // Names go behind the files, where kernels can compare them with symbol names.
    std::vector<u32> put_strings(const std::vector<std::string>& v) {
        std::string s; std::vector<u32> r;
        for (const auto& x : v) { r.push_back((u32)(strings_at + strings_used + s.size())); s.append(x.c_str(), x.size() + 1); }
        if (strings_used + s.size() > STRINGS_BYTES) throw LinkError("too many custom sections or symbol options");
        if (!s.empty()) LK_CHECK(cudaMemcpy(g_pool.blob + strings_at + strings_used, s.data(), s.size(), cudaMemcpyHostToDevice));
        strings_used += s.size();
        return r;
    }

    // ---- 2. Give every distinct name a number ----
    void intern() {
        c.nfiles = (u32)files.size();
        c.files = upload(files);
        c.cnt = dev_fill<u32>(CN_COUNT, 0);
        c.err = dev<LErr>(LK_MAX_ERR);
        run(k_file_hdr, c.nfiles);
        counts();
        files = download(c.files, files.size());
        u64 g = 0; std::vector<u32> bases;
        for (auto& f : files) { f.gbase = (u32)g; bases.push_back(f.gbase); g += f.nsym - f.nlocal; }
        if (g >= IDX_MASK / 2) throw LinkError("too many symbols");
        c.G = c.GA = (u32)g;
        LK_CHECK(cudaMemcpy((void*)c.files, files.data(), files.size() * sizeof(LFile), cudaMemcpyHostToDevice));
        c.gbases = upload(bases); c.ver_str = upload(h_verstr);
        std::vector<std::string> wn;
        for (const auto& w : cfg.wrap) { wn.push_back(w); wn.push_back("__wrap_" + w); wn.push_back("__real_" + w); wn.push_back(w); }
        c.nwrap = (u32)wn.size() / 2;
        if (c.nwrap) c.wrap = upload(put_strings(wn));
        for (c.seed = 0;; c.seed++) {
            c.in_file = dev<u32>(c.G); c.in_name = dev<u32>(2ull * c.G); c.in_hash = dev<u64>(2ull * c.G); c.in_gid = dev<u32>(2ull * c.G);
            run(k_hash, c.G);
            if (counts()[CN_AT]) { c.GA = 2 * c.G; run(k_hash_alias, c.G); }
            c.flag = dev<u32>(c.GA + 1); c.scan = dev<u32>(c.GA + 1);
            u32 slots = 1024;
            while (slots < c.GA + c.GA / 2) slots *= 2;
            c.ht_mask = slots - 1;
            c.ht_key = dev_fill<u64>(slots, 0); c.ht_first = dev_fill<u32>(slots, 0xff); c.ht_gid = dev<u32>(slots);
            run(k_intern, c.GA);
            run(k_first, c.GA);
            LK_CHECK(cudaMemsetAsync(c.flag + c.GA, 0, 4));
            scan(c.flag, c.scan, c.GA + 1);
            c.N = download(c.scan + c.GA, 1)[0];
            c.rep = dev<u32>(c.N);
            run(k_number, c.GA);
            run(k_gid, c.GA);
            // Different names with one hash: another seed separates them.
            if (!download(c.cnt + CN_ERR, 1)[0]) break;
            if (c.seed == 3) counts();
            zero_count(CN_ERR);
        }
    }

    // ---- 3. Decide which files take part, and which definition wins ----
    void resolve() {
        c.live_best = dev_fill<u32>(c.N, 0xff); c.ext_best = dev_fill<u32>(c.N, 0xff); c.dso_best = dev_fill<u32>(c.N, 0xff);
        c.gfl = dev_fill<u32>(c.N, 0); c.com_size = dev_fill<u64>(c.N, 0); c.com_align = dev_fill<u32>(c.N, 0);
        h_round.assign(files.size(), NONE);
        for (size_t i = 0; i < files.size(); i++) if (!files[i].is_dso && !files[i].lazy) h_round[i] = 0;
        c.round = upload(h_round); c.needed = dev_fill<u8>(files.size(), 0);
        run(k_ext, c.GA);
        for (c.cur = 0;; c.cur++) {
            zero_count(CN_PULL);
            run(k_mark, c.G); run(k_pull, c.G);
            if (counts()[CN_PULL]) continue;
            run(k_needed, c.G); run(k_pull_dso, c.G);
            if (!counts()[CN_PULL]) break;
        }
        h_round = download(c.round, files.size());
        u64 s = 0, l = 0; std::vector<u32> sb, lb;
        for (u32 i = 0; i < files.size(); i++) {
            if (h_round[i] == NONE || files[i].is_dso) continue;
            live.push_back(i); files[i].sbase = (u32)s; files[i].lbase = (u32)l;
            sb.push_back((u32)s); lb.push_back((u32)l);
            s += files[i].shnum; l += files[i].nlocal;
        }
        if ((s + l + c.N) >> 31) throw LinkError("too many sections or symbols");
        c.S = (u32)s; c.L = (u32)l; c.NS = c.N + c.L; c.nlive = (u32)live.size();
        c.files = upload(files); c.lf = upload(live); c.lf_s = upload(sb); c.lf_l = upload(lb);
        c.sec = dev<GSec>(c.S);
        run(k_sec_init, c.S); run(k_sec, c.S);
        std::vector<u32> n = counts();
        if (n[CN_EXECSTACK]) cfg.exec_stack = true;
        if (n[CN_COMPRESSED] && !decompress()) {
            // Part of the debug information would only confuse a debugger.
            fprintf(stderr, "gpucc: link: warning: debug information is left out, because some of it is compressed in a format other than zlib\n");
            c.strip_debug = 1;
            run(k_sec_init, c.S); run(k_sec, c.S);
        }
        if (n[CN_GROUPS]) {
            u32 slots = 64; while (slots < 2 * n[CN_GROUPS]) slots *= 2;
            c.grp_mask = slots - 1; c.grp_key = dev_fill<u64>(slots, 0); c.grp_first = dev_fill<u32>(slots, 0xff);
            run(k_group_claim, c.S); run(k_group_drop, c.S);
        }
        LK_CHECK(cudaMemsetAsync(c.live_best, 0xff, 4ull * c.N));
        LK_CHECK(cudaMemsetAsync(c.com_size, 0, 8ull * c.N)); LK_CHECK(cudaMemsetAsync(c.com_align, 0, 4ull * c.N));
        // References are counted again; what the libraries refer to stays known.
        run(k_reset_refs, c.N);
        run(k_resolve, c.G);
        if (!cfg.allow_multiple) run(k_duplicates, c.G);
        run(k_needed, c.G);
        if (!cfg.allow_shlib_undefined && !cfg.allow_undefined) library_undefined();
        for (u32** p : {&c.s_kind, &c.s_def, &c.s_type, &c.s_sec, &c.s_flags, &c.s_undef, &c.copy_off, &c.dynidx}) *p = dev<u32>(c.NS);
        c.s_val = dev<u64>(c.NS);
        run(k_kind, c.NS);
        tls_common = counts()[CN_TLSCOMMON];
        h_needed = download(c.needed, files.size());
    }
    // Debug sections compressed by the assembler. Each is a stream of its own, so a
    // few CPU cores share them. False if one uses a format that is not known here.
    bool decompress() {
        struct Job { const u8* src; size_t src_size; Unpacked to; const char* name; u32 file; };
        std::vector<Job> jobs;
        size_t base = align_up(strings_at + STRINGS_BYTES + 64, 4096), at = base;
        for (u32 f : live) {
            const u8* d = in.inputs[f].data;
            const Elf64_Shdr* sh = (const Elf64_Shdr*)(d + (files[f].shoff - files[f].off));
            for (u32 i = 1; i < files[f].shnum; i++) {
                if (!(sh[i].sh_flags & SHF_COMPRESSED) || sh[i].sh_flags & SHF_ALLOC || sh[i].sh_type == SHT_NOBITS) continue;
                Elf64_Chdr h;
                if (sh[i].sh_size < sizeof h) throw LinkError(in.inputs[f].display() + ": damaged compressed section");
                memcpy(&h, d + sh[i].sh_offset, sizeof h);
                if (h.ch_type != ELFCOMPRESS_ZLIB) return false;
                // deflate cannot shrink data by more than about 1032 times
                if (h.ch_size / 1040 > sh[i].sh_size || !h.ch_addralign || h.ch_addralign & (h.ch_addralign - 1) || h.ch_addralign > 4096) throw LinkError(in.inputs[f].display() + ": damaged compressed section");
                jobs.push_back({d + sh[i].sh_offset + sizeof h, sh[i].sh_size - sizeof h, Unpacked{files[f].sbase + i, 0, (u32)h.ch_addralign, h.ch_size}, section_name_at(f, i), f});
                jobs.back().to.off = (u32)at;
                at = align_up(at + h.ch_size, 16);
                if (at >> 32) throw LinkError("the input files are larger than 4 GB");
            }
        }
        std::vector<u8> out(at - base);
        std::atomic<size_t> next{0}, bad{(size_t)-1};
        auto work = [&]() { for (size_t k; (k = next++) < jobs.size();) if (!zlib_decode(jobs[k].src, jobs[k].src_size, out.data() + (jobs[k].to.off - base), jobs[k].to.size)) bad = k; };
        std::vector<std::thread> th;
        for (size_t k = 1; k < std::min<size_t>(4, jobs.size()); k++) th.emplace_back(work);
        work();
        for (auto& t : th) t.join();
        if (bad != (size_t)-1) throw LinkError(in.inputs[jobs[bad].file].display() + ": damaged compressed section " + jobs[bad].name);
        g_pool.need_blob(at + 64, base);
        c.blob = g_pool.blob;
        if (!out.empty()) LK_CHECK(cudaMemcpy(g_pool.blob + base, out.data(), out.size(), cudaMemcpyHostToDevice));
        std::vector<Unpacked> u;
        for (const auto& j : jobs) u.push_back(j.to);
        c.unpacked = upload(u);
        run(k_unpacked, u.size());
        return true;
    }
    void library_undefined() {
        counts();
        run(k_dso_undefined, c.G);
        u32 n = download(c.cnt + CN_ERR, 1)[0];
        if (!n) return;
        std::string m; u32 shown = 0;
        auto e = download(c.err, std::min(n, LK_MAX_ERR));
        std::sort(e.begin(), e.end(), [](const LErr& a, const LErr& b) { return std::tie(a.file, a.a) < std::tie(b.file, b.a); });
        for (const auto& x : e) {
            const char* name = (const char*)in.inputs[x.file].dynstr + x.a;
            bool found = false;
            for (const auto& l : in.inputs) {
                const Elf64_Sym* s = (const Elf64_Sym*)l.dynsym;
                for (u32 i = l.dynsym_locals; i < l.n_dynsym && !found; i++) found = s[i].st_shndx != SHN_UNDEF && s[i].st_name < l.dynstr_size && !strcmp((const char*)l.dynstr + s[i].st_name, name);
            }
            if (found || shown++ >= 10) continue;
            m += (m.empty() ? "" : "\n") + in.inputs[x.file].path + ": undefined reference to `" + name + "' (--allow-shlib-undefined links anyway)";
        }
        if (shown) throw LinkError(m);
        zero_count(CN_ERR);
    }
    bool tls_common = false;
    bool uses(size_t i) const { return files[i].is_dso && (h_needed[i] || !files[i].as_needed); }

    // ---- 4. Output sections, and the place of each input section ----
    static int rank_of(const std::string& n, u64 fl, u32 type) {
        if (!(fl & SHF_ALLOC)) return RK_DEBUG;
        if (fl & SHF_EXECINSTR) return n == ".init" ? RK_INIT : n == ".text" ? RK_TEXT : n == ".fini" ? RK_FINI : RK_EXEC;
        if (!(fl & SHF_WRITE)) return type == SHT_NOTE ? RK_NOTE : n == ".rodata" ? RK_RODATA : n == ".eh_frame" ? RK_EH : RK_RO;
        if (fl & SHF_TLS) return type == SHT_NOBITS ? RK_TBSS : RK_TDATA;
        if (n == ".preinit_array") return RK_PREINIT;
        if (n == ".init_array") return RK_INITARR;
        if (n == ".fini_array") return RK_FINIARR;
        if (n == ".data.rel.ro") return RK_RELRO;
        if (type == SHT_NOBITS) return n == ".bss" ? RK_BSS : RK_NOBITS;
        return n == ".data" ? RK_DATA : RK_RW;
    }
    u32 nmerge = 0; int eh = -1; u64 eh_size = 0; u32 nfde = 0;
    struct Pool { u32 osec, align, entsize; u64 size, off; };
    std::vector<Pool> pools;

    void sections() {
        c.on_key = dev_fill<u64>(OS_SLOTS, 0); c.on_rep = dev_fill<u32>(OS_SLOTS, 0xff); c.on_known = dev_fill<u32>(OS_SLOTS, 0xff);
        c.on_flags = dev_fill<u32>(OS_SLOTS, 0); c.on_align = dev_fill<u32>(OS_SLOTS, 0); c.on_count = dev_fill<u32>(OS_SLOTS, 0);
        run(k_osec_name, c.S);
        nmerge = counts()[CN_MERGE];
        auto rep = download(c.on_rep, OS_SLOTS), known = download(c.on_known, OS_SLOTS), fl = download(c.on_flags, OS_SLOTS), al = download(c.on_align, OS_SLOTS);
        std::vector<u32> sb;
        for (u32 i : live) sb.push_back(files[i].sbase);
        for (u32 s = 0; s < OS_SLOTS; s++) {
            if (rep[s] == NONE) continue;
            OutSec o;
            u32 fi = live[std::upper_bound(sb.begin(), sb.end(), rep[s]) - sb.begin() - 1];
            const Elf64_Shdr* sh = (const Elf64_Shdr*)(in.inputs[fi].data + (files[fi].shoff - files[fi].off)) + (rep[s] - files[fi].sbase);
            o.name = known[s] == NONE ? section_name(fi, rep[s] - files[fi].sbase) : known_section(known[s]);
            o.type = !(fl[s] >> 31) ? (u32)SHT_NOBITS : sh->sh_type == SHT_NOBITS || o.name == ".eh_frame" ? (u32)SHT_PROGBITS : sh->sh_type;
            if (o.name == ".init_array") o.type = SHT_INIT_ARRAY;
            if (o.name == ".fini_array") o.type = SHT_FINI_ARRAY;
            o.flags = fl[s] & 0x7fffffff; o.align = al[s]; o.size = 0; o.entsize = 0; o.slot = s; o.first = rep[s];
            o.rank = rank_of(o.name, o.flags, o.type);
            if ((o.flags & SHF_WRITE) && (o.flags & SHF_EXECINSTR)) throw LinkError("section " + o.name + " is writable in one file and executable in another, which is not supported");
            os.push_back(o);
        }
        std::sort(os.begin(), os.end(), [](const OutSec& a, const OutSec& b) { return std::tie(a.rank, a.first) < std::tie(b.rank, b.first); });
        if (os.size() > 8000) throw LinkError("too many output sections");
        std::vector<u32> slot(OS_SLOTS, 0);
        for (u32 i = 0; i < os.size(); i++) { slot[os[i].slot] = i; if (os[i].name == ".eh_frame" && os[i].alloc()) eh = (int)i; }
        c.slot_osec = upload(slot); c.nosec = (u32)os.size();
        c.sk = dev<u32>(c.S + 1); c.sv = dev<u32>(c.S + 1);
        run(k_layout_key, c.S);
        u32 *mk = nullptr, *mv = nullptr;
        if (nmerge) { // before the sort below, because both use the same arrays
            u32 *k0 = c.sk, *v0 = c.sv;
            c.sk = mk = dev<u32>(c.S); c.sv = mv = dev<u32>(c.S);
            run(k_merge_key, c.S);
            c.sk = k0; c.sv = v0;
            sort(mk, mv, c.S);
        }
        sort(c.sk, c.sv, c.S);
        u64 most = std::max(c.S, c.N) + 1;
        c.pl = dev<Place>(most); c.plo = dev<Place>(most);
        c.osec_end = dev_fill<u64>(os.size(), 0); c.osec_first = dev_fill<u32>(os.size(), 0);
        run(k_place_sections, c.S);
        scan(c.pl, c.plo, c.S);
        run(k_placed_sections, c.S);
        if (nmerge) merge(mk, mv);
        auto end = download(c.osec_end, os.size());
        for (size_t i = 0; i < os.size(); i++) os[i].size = end[i];
        for (auto& p : pools) {
            OutSec& o = os[p.osec];
            p.off = o.size = align_up(o.size, p.align);
            o.size += p.size; o.align = std::max(o.align, p.align);
        }
    }
    void merge(u32* keys, u32* order) {
        std::vector<u32> k = download(keys, nmerge);
        std::vector<GSec> sec;
        c.m_sec = order; c.M = nmerge;
        run(k_merge_index, c.M);
        // Only sizes are needed here, but the sections sit apart from each other.
        u32* sz = dev<u32>(c.M); u32* keep = c.flag; c.flag = sz;
        run(k_merge_size, c.M);
        std::vector<u32> size = download(sz, c.M);
        c.flag = keep;
        std::vector<u32> pool(c.M), base(c.M), align;
        u64 chunks = 0;
        for (u32 i = 0; i < c.M; i++) {
            if (!i || k[i] != k[i - 1]) { u32 a = 1u << (k[i] >> 8 & 15); pools.push_back({k[i] >> 12, a, k[i] >> 1 & 127, 0, 0}); align.push_back(a); }
            pool[i] = (u32)pools.size() - 1; base[i] = (u32)chunks;
            chunks += (size[i] + MERGE_CHUNK - 1) / MERGE_CHUNK;
        }
        if (chunks >> 31) throw LinkError("too much mergeable data");
        c.C = (u32)chunks; c.m_pool = upload(pool); c.m_cbase = upload(base); c.pool_align = upload(align);
        c.mc_cnt = dev<u32>(c.C + 1); c.mc_off = dev<u32>(c.C + 1);
        run(k_piece_count, c.C);
        LK_CHECK(cudaMemsetAsync(c.mc_cnt + c.C, 0, 4));
        scan(c.mc_cnt, c.mc_off, c.C + 1);
        c.P = download(c.mc_off + c.C, 1)[0];
        c.p_off = dev<u32>(c.P); c.p_len = dev<u32>(c.P); c.p_m = dev<u32>(c.P); c.p_rep = dev<u32>(c.P); c.p_hash = dev<u64>(c.P); c.p_out = dev<u64>(c.P);
        c.m_pbase = dev<u32>(c.M);
        run(k_piece_list, c.C); run(k_piece_base, c.M);
        u32 slots = 1024; while (slots < 1.5 * c.P) slots *= 2;
        c.pt_mask = slots - 1; c.pt_key = dev_fill<u64>(slots, 0); c.pt_first = dev_fill<u32>(slots, 0xff);
        run(k_piece_hash, c.P);
        Place *a = c.pl, *b = c.plo;
        c.pl = dev<Place>(c.P); c.plo = dev<Place>(c.P);
        run(k_piece_same, c.P);
        scan(c.pl, c.plo, c.P);
        c.pool_end = dev<u64>(pools.size());
        run(k_piece_placed, c.P);
        auto end = download(c.pool_end, pools.size());
        for (size_t i = 0; i < pools.size(); i++) pools[i].size = end[i];
        c.pl = a; c.plo = b;
    }
    void eh_frame() {
        if (eh < 0) return;
        c.e_sec = c.sv + download(c.osec_first + eh, 1)[0];
        c.E = download(c.on_count + os[eh].slot, 1)[0];
        c.e_cnt = dev<V8>(c.E + 1); c.e_off = dev<V8>(c.E + 1);
        LK_CHECK(cudaMemsetAsync(c.e_cnt + c.E, 0, sizeof(V8)));
        run(k_eh_count, c.E);
        scan(c.e_cnt, c.e_off, c.E + 1);
        V8 t = download(c.e_off + c.E, 1)[0];
        c.nrec = t.v[0]; nfde = t.v[2];
        c.rec = dev<EhRec>(c.nrec);
        run(k_eh_list, c.E);
        eh_size = t.v[1] + 4;
        os[eh].size = eh_size;
    }

    // ---- 5. Symbols the linker defines ----
    void ask(const std::string& name, u32 claim, u64 value = 0) {
        if (qindex.count(name)) return;
        qindex[name] = (u32)qs.size(); qname.push_back(name); qs.push_back(QSym{0, claim, NONE, 0, 0, 0, value});
    }
    static bool c_name(const std::string& s) {
        if (s.empty() || isdigit((unsigned char)s[0])) return false;
        for (char ch : s) if (!isalnum((unsigned char)ch) && ch != '_') return false;
        return true;
    }
    void linker_symbols() {
        ask(cfg.entry, 0); ask("_init", 0); ask("_fini", 0);
        for (const auto& d : cfg.defsym) ask(d.first, K_ABS, d.second);
        for (const char* n : {"__ehdr_start", "__executable_start", "__bss_start", "_edata", "edata", "_end", "end", "_etext", "etext", "__etext",
                              "__init_array_start", "__init_array_end", "__fini_array_start", "__fini_array_end", "__preinit_array_start", "__preinit_array_end",
                              "__rela_iplt_start", "__rela_iplt_end", "_GLOBAL_OFFSET_TABLE_", "__GNU_EH_FRAME_HDR", "_TLS_MODULE_BASE_"}) ask(n, K_LINKER);
        if (c.dynamic || cfg.pie) ask("_DYNAMIC", K_LINKER);
        for (const auto& o : os) if (c_name(o.name)) { ask("__start_" + o.name, K_LINKER); ask("__stop_" + o.name, K_LINKER); }
        auto at = put_strings(qname);
        for (size_t i = 0; i < qs.size(); i++) qs[i].name = at[i];
        c.q = upload(qs);
        run(k_lookup, qs.size());
        run(k_tls_base, c.N ? qs.size() : 0);
    }

    // ---- 6. What the relocations need ----
    u64 copy_size = 0, common_size = 0, tcommon_size = 0; u32 copy_align = 1, common_align = 1, tcommon_align = 1;
    bool textrel = false, has_rel = false, has_sym = false;

    void relocations() {
        c.rbase = dev<u32>(c.S + 1);
        run(k_rel_count, c.S + 1);
        scan(c.rbase, c.rbase, c.S + 1);
        c.R = download(c.rbase + c.S, 1)[0];
        c.r_rel = dev<u32>(c.R + 1ull); c.r_sym = dev<u32>(c.R + 1ull);
        run(k_scan_relocs, c.R);
        run(k_undefined, c.NS);
        std::vector<u32> n = counts();
        if (n[CN_UNDEF]) undefined(n[CN_UNDEF]);
        textrel = n[CN_TEXTREL]; has_rel = n[CN_RELATIVE]; has_sym = n[CN_SYMDYN];
        if (textrel) fprintf(stderr, "gpucc: link: warning: read-only sections contain addresses that must be set at load time (DT_TEXTREL)\n");
        if (has_rel) { LK_CHECK(cudaMemsetAsync(c.r_rel + c.R, 0, 4)); scan(c.r_rel, c.r_rel, c.R + 1ull); c.nrel_sec = download(c.r_rel + c.R, 1)[0]; }
        if (has_sym) { LK_CHECK(cudaMemsetAsync(c.r_sym + c.R, 0, 4)); scan(c.r_sym, c.r_sym, c.R + 1ull); c.nsym_sec = download(c.r_sym + c.R, 1)[0]; }
        copies();
        for (int tls = 0; tls <= (tls_common ? 1 : 0); tls++) {
            if (!c.N) break;
            c.cur = tls;
            run(k_place_commons, c.N); scan(c.pl, c.plo, c.N); run(k_placed_commons, c.N);
            auto r = download((u64*)c.scan, 2);
            (tls ? tcommon_size : common_size) = r[0]; (tls ? tcommon_align : common_align) = (u32)r[1];
        }
        c.s_cnt = dev<V8>(c.NS + 1ull); c.s_idx = dev<V8>(c.NS + 1ull);
        run(k_count_slots, c.NS + 1ull);
        scan(c.s_cnt, c.s_idx, c.NS + 1ull);
        V8 t = download(c.s_idx + c.NS, 1)[0];
        c.ngot = t.v[SC_GOT]; c.ngottp = t.v[SC_GOTTP]; c.nplt = t.v[SC_PLT]; c.niplt = t.v[SC_IPLT];
        c.nrelative = c.nrel_sec + t.v[SC_RELGOT]; c.nsym_got = t.v[SC_SYMGOT]; c.nimp = t.v[SC_IMP]; c.nexp = t.v[SC_EXP];
        // About four names per bucket and twelve filter bits per name, as ld does.
        c.nbuckets = std::max(1u, c.nexp / 4); if (c.nbuckets > 2) c.nbuckets |= 1;
        c.bloom_words = 1; while (c.bloom_words * 64 < c.nexp * 12) c.bloom_words *= 2;
        c.e_sid = dev<u32>(c.nexp); c.e_hash = dev<u32>(c.nexp); c.e_order = dev<u32>(c.nexp); c.e_key = dev<u32>(c.nexp);
        run(k_export_key, c.N);
        if (c.nexp) { sort(c.e_key, c.e_order, c.nexp); run(k_export_index, c.nexp); }
        c.t_cnt = dev<V8>(c.NS + 1ull); c.t_idx = dev<V8>(c.NS + 1ull);
        run(k_count_syms, c.NS + 1ull);
        scan(c.t_cnt, c.t_idx, c.NS + 1ull);
        tsize = download(c.t_idx + c.NS, 1)[0];
        c.nlocalsym = tsize.v[TC_LOCAL];
    }
    V8 tsize{};
    void undefined(u32 total) {
        auto e = download(c.err, std::min(total, LK_MAX_ERR));
        std::sort(e.begin(), e.end(), [](const LErr& a, const LErr& b) { return a.a < b.a; });
        auto rb = download(c.rbase, c.S + 1ull);
        std::string m;
        for (size_t i = 0; i < e.size() && i < 20; i++) {
            u32 s = (u32)(std::upper_bound(rb.begin(), rb.begin() + c.S, (u32)e[i].a) - rb.begin() - 1);
            GSec g = download(c.sec + s, 1)[0];
            Elf64_Rela r = download((const Elf64_Rela*)(c.blob + g.rela_off) + (e[i].a - rb[s]), 1)[0];
            m += (i ? "\n" : "") + in.inputs[g.file].display() + ":(" + section_name(g.file, g.shndx) + fmt("+0x%llx): undefined reference to `", (unsigned long long)r.r_offset) + symbol_name(e[i].sid) + "'";
        }
        if (total > 20) m += fmt("\n(and %u more undefined symbols)", total - 20);
        throw LinkError(m);
    }
    std::vector<CopySym> groups;
    void copies() {
        c.ncopies = 4096; c.copies = dev<CopySym>(c.ncopies);
        run(k_copies, c.N);
        u32 n = counts()[CN_COPY];
        if (n > c.ncopies) throw LinkError("more than 4096 variables of shared libraries need a copy; compile with -fPIC");
        if (!n) return;
        auto v = download(c.copies, n);
        std::sort(v.begin(), v.end(), [](const CopySym& a, const CopySym& b) { return std::tie(a.file, a.value, a.sid) < std::tie(b.file, b.value, b.sid); });
        for (const auto& s : v) {
            if (!groups.empty() && groups.back().file == s.file && groups.back().value == s.value) { groups.back().size = std::max(groups.back().size, s.size); continue; }
            groups.push_back(s); groups.back().rep = s.sid;
        }
        for (auto& g : groups) {
            // The variable's address in its library shows how it was aligned.
            u32 a = g.value ? (u32)std::min<u64>(g.value & (0 - g.value), 64) : 64;
            copy_size = align_up(copy_size, a); g.off = (u32)copy_size; copy_size += g.size; copy_align = std::max(copy_align, a);
            if (copy_size >> 31) throw LinkError("variables copied from shared libraries are too large");
        }
        c.copy_groups = upload(groups); c.ncopy_groups = (u32)groups.size();
        run(k_copy_alias, c.G); run(k_copy_alias_v, c.N);
    }

    // ---- 7. Sections made by the linker, addresses, headers ----
    std::string dynstr_tail; std::vector<u8> verneed; u32 nverneed = 0; std::vector<u16> ver_map;
    std::vector<Elf64_Dyn> dyn; std::vector<u32> needed_at; u32 rpath_at = 0;
    std::vector<u32> order; // output order, indices into os
    u64 alloc_end = 0, relro_end = 0, shoff = 0; std::vector<Elf64_Phdr> ph; std::string shstr;

    int find(const char* n) const { for (size_t i = 0; i < os.size(); i++) if (os[i].name == n) return (int)i; return -1; }
    int add(const char* n, int rank, u32 type, u64 fl, u32 al, u64 size, u64 ent = 0, const char* link = "") {
        OutSec o; o.name = n; o.rank = rank; o.type = type; o.flags = fl; o.align = al; o.size = size; o.entsize = ent; o.link = link;
        os.push_back(o);
        return (int)os.size() - 1;
    }
    static u32 sysv_hash(const std::string& s) { u32 h = 0; for (u8 ch : s) { h = (h << 4) + ch; u32 g = h & 0xf0000000; if (g) h ^= g >> 24; h &= ~g; } return h; }

    void dynamic_strings() {
        u32 base = 1 + tsize.v[TC_DYNSTR];
        auto add_str = [&](const std::string& s) { u32 r = base + (u32)dynstr_tail.size(); dynstr_tail.append(s.c_str(), s.size() + 1); return r; };
        ver_map.assign(h_verstr.size(), VER_NDX_GLOBAL);
        u32* keep = c.flag; c.flag = dev_fill<u32>(h_verstr.size(), 0);
        run(k_versions, c.N);
        auto used = download(c.flag, h_verstr.size());
        c.flag = keep;
        size_t last_need = 0; u16 next = 2;
        for (size_t i = 0; i < files.size(); i++) {
            if (!uses(i)) continue;
            const LinkInput& x = in.inputs[i];
            needed_at.push_back(add_str(x.soname));
            std::vector<Elf64_Vernaux> aux;
            for (u32 v = 2; v < files[i].nver; v++) {
                if (!used[files[i].verbase + v]) continue;
                std::string name = (const char*)x.dynstr + x.ver_names[v];
                ver_map[files[i].verbase + v] = next;
                aux.push_back(Elf64_Vernaux{sysv_hash(name), 0, next++, add_str(name), sizeof(Elf64_Vernaux)});
            }
            if (aux.empty()) continue;
            aux.back().vna_next = 0;
            Elf64_Verneed vn{1, (u16)aux.size(), needed_at.back(), sizeof(Elf64_Verneed), 0};
            if (nverneed++) ((Elf64_Verneed*)(verneed.data() + last_need))->vn_next = (u32)(verneed.size() - last_need);
            last_need = verneed.size();
            verneed.insert(verneed.end(), (u8*)&vn, (u8*)(&vn + 1));
            verneed.insert(verneed.end(), (u8*)aux.data(), (u8*)(aux.data() + aux.size()));
        }
        if (!cfg.rpath.empty()) rpath_at = add_str(cfg.rpath);
    }

    void layout() {
        const u64 A = SHF_ALLOC, W = SHF_WRITE;
        c.dynstr_size = 0;
        bool has_dynamic = c.dynamic || cfg.pie;
        if (c.dynamic) dynamic_strings(); else ver_map.assign(1, 0);
        u32 ndyn = 1 + c.nimp + c.nexp, nrela = c.nrelative + c.nsym_sec + c.nsym_got + (u32)groups.size();
        if (c.dynamic) add(".interp", RK_INTERP, SHT_PROGBITS, A, 1, cfg.interp.size() + 1);
        if (cfg.build_id) add(".note.gnu.build-id", RK_NOTE, SHT_NOTE, A, 4, 36);
        if (has_dynamic) {
            add(".gnu.hash", RK_HASH, SHT_GNU_HASH, A, 8, 16 + 8ull * c.bloom_words + 4ull * c.nbuckets + 4ull * c.nexp, 0, ".dynsym");
            os[add(".dynsym", RK_DYNSYM, SHT_DYNSYM, A, 8, 24ull * ndyn, 24, ".dynstr")].info = 1;
            add(".dynstr", RK_DYNSTR, SHT_STRTAB, A, 1, 1 + tsize.v[TC_DYNSTR] + dynstr_tail.size());
            if (nverneed) {
                add(".gnu.version", RK_VERSYM, SHT_GNU_versym, A, 2, 2ull * ndyn, 2, ".dynsym");
                os[add(".gnu.version_r", RK_VERNEED, SHT_GNU_verneed, A, 8, verneed.size(), 0, ".dynstr")].info = nverneed;
            }
        }
        if (nrela) add(".rela.dyn", RK_RELA, SHT_RELA, A, 8, 24ull * nrela, 24, has_dynamic ? ".dynsym" : "");
        if (c.nplt + c.niplt) {
            add(".rela.plt", RK_RELAPLT, SHT_RELA, A, 8, 24ull * (c.nplt + c.niplt), 24, has_dynamic ? ".dynsym" : "");
            add(".plt", RK_PLT, SHT_PROGBITS, A | SHF_EXECINSTR, 16, 16ull * (c.nplt + c.niplt), 16);
        }
        bool eh_hdr = eh >= 0 && cfg.eh_frame_hdr;
        if (eh_hdr) add(".eh_frame_hdr", RK_EHHDR, SHT_PROGBITS, A, 4, 12 + 8ull * nfde);
        u32 ndt = 40 + (u32)needed_at.size();
        if (has_dynamic) add(".dynamic", RK_DYNAMIC, SHT_DYNAMIC, A | W, 8, 16ull * ndt, 16, ".dynstr");
        u64 slots = GOT_RESERVED + (u64)c.ngot + c.ngottp + c.nplt + c.niplt;
        add(".got", RK_GOT, SHT_PROGBITS, A | W, 8, 8 * slots, 8);
        u64 common_off = 0, copy_off = 0, tcommon_off = 0;
        if (common_size || copy_size || find(".bss") < 0) {
            int b = find(".bss"); if (b < 0) b = add(".bss", RK_BSS, SHT_NOBITS, A | W, 1, 0);
            OutSec& o = os[b];
            common_off = align_up(o.size, common_align); copy_off = align_up(common_off + common_size, copy_align);
            o.size = copy_off + copy_size; o.align = std::max({o.align, common_align, copy_align});
        }
        if (tcommon_size) {
            int b = find(".tbss"); if (b < 0) b = add(".tbss", RK_TBSS, SHT_NOBITS, A | W | SHF_TLS, 1, 0);
            tcommon_off = align_up(os[b].size, tcommon_align); os[b].size = tcommon_off + tcommon_size; os[b].align = std::max(os[b].align, tcommon_align);
        }
        if (!cfg.strip_all) {
            c.symtab_foff = 1; // set for real below
            os[add(".symtab", RK_SYMTAB, SHT_SYMTAB, 0, 8, 24ull * (1 + tsize.v[TC_LOCAL] + tsize.v[TC_GLOBAL]), 24, ".strtab")].info = 1 + tsize.v[TC_LOCAL];
            add(".strtab", RK_STRTAB, SHT_STRTAB, 0, 1, 1 + (u64)tsize.v[TC_STR]);
        }
        add(".shstrtab", RK_SHSTRTAB, SHT_STRTAB, 0, 1, 0);

        // Empty sections would only be noise, but a symbol may still refer to one.
        for (u32 i = 0; i < os.size(); i++) order.push_back(i);
        std::stable_sort(order.begin(), order.end(), [&](u32 a, u32 b) { return os[a].rank < os[b].rank; });
        shstr.assign(1, '\0');
        std::vector<u32> name_at(os.size());
        for (u32 k = 0; k < order.size(); k++) { os[order[k]].shndx = k + 1; name_at[order[k]] = (u32)shstr.size(); shstr += os[order[k]].name; shstr += '\0'; }
        os.back().size = shstr.size();
        if (order.size() > 65000) throw LinkError("too many output sections");

        // Segments: a new one starts where the group of ten in Rank changes, except
        // that both writable groups share one, with a page boundary between them.
        u64 base = cfg.pie ? 0 : 0x400000;
        const u64 page = 4096;
        u32 nseg = 0; int prev = -1, notes = 0; bool tls = false;
        for (u32 i : order) {
            if (!os[i].alloc()) break;
            int g = os[i].rank / 10;
            if (g != prev && g != 5) nseg++; else if (g == 5 && prev != 4 && prev != 5) nseg++;
            prev = g; notes += os[i].type == SHT_NOTE; tls |= os[i].tls();
        }
        u32 nph = nseg + notes + tls + (c.dynamic ? 2 : 0) + has_dynamic + eh_hdr + 1 + 1 /* stack, relro */;
        u64 at = base + 64 + 56ull * nph;
        prev = 1;
        u64 seg_align = page, tls_align = 1, tls_end = 0;
        for (u32 i : order) if (os[i].alloc()) { seg_align = std::max<u64>(seg_align, os[i].align); if (os[i].tls()) tls_align = std::max<u64>(tls_align, os[i].align); }
        if (seg_align > page) base = align_up(base, seg_align), at = base + 64 + 56ull * nph;
        bool first_tls = true; u64 tls_next = 0;
        for (u32 i : order) {
            OutSec& o = os[i];
            if (!o.alloc()) break;
            int g = o.rank / 10;
            if (g != prev) { if (prev == 4) relro_end = align_up(at, page); at = align_up(at, page); prev = g; }
            if (o.tls()) {
                // .tbss only takes room in each thread's copy, so the next section overlaps it.
                if (first_tls) { at = align_up(at, tls_align); c.tls_start = at; tls_next = at; first_tls = false; }
                o.addr = align_up(tls_next, o.align); tls_next = o.addr + o.size; tls_end = tls_next;
                if (!o.nobits()) at = tls_next;
            } else { o.addr = align_up(at, o.align); at = o.addr + o.size; }
            o.off = o.addr - base;
            if (!o.nobits()) alloc_end = o.addr + o.size - base;
            if (at - base > 0x7fffffffull) throw LinkError("the program is larger than 2 GB");
        }
        if (!relro_end) relro_end = align_up(at, page);
        u64 mem_end = at;
        if (tls) c.tp = c.tls_start + align_up(tls_end - c.tls_start, tls_align);
        u64 off = alloc_end;
        for (u32 i : order) {
            OutSec& o = os[i];
            if (o.alloc()) { if (o.nobits() && o.off > alloc_end) o.off = alloc_end; continue; }
            o.off = align_up(off, o.align); off = o.off + (o.nobits() ? 0 : o.size);
        }
        shoff = align_up(off, 8);
        c.img_size = shoff + 64 * (order.size() + 1);
        c.img_base = base;

        // Program headers
        auto phdr = [&](u32 type, u32 fl, u64 a, u64 filesz, u64 memsz, u64 al) { ph.push_back(Elf64_Phdr{type, fl, a - base, a, a, filesz, memsz, al}); };
        auto phsec = [&](u32 type, u32 fl, const OutSec& o) { phdr(type, fl, o.addr, o.nobits() ? 0 : o.size, o.size, o.align); };
        auto sec = [&](const char* n) -> OutSec& { return os[find(n)]; };
        if (c.dynamic) { phdr(PT_PHDR, PF_R, base + 64, 56ull * nph, 56ull * nph, 8); phsec(PT_INTERP, PF_R, sec(".interp")); }
        prev = -1;
        for (size_t k = 0; k < order.size() && os[order[k]].alloc();) {
            int g = os[order[k]].rank / 10;
            u64 start = k ? os[order[k]].addr & ~(page - 1) : base, fend = start, mend = start;
            for (; k < order.size() && os[order[k]].alloc(); k++) {
                const OutSec& o = os[order[k]]; int h = o.rank / 10;
                if (h != g && !(g == 4 && h == 5)) break;
                if (!o.nobits()) fend = std::max(fend, o.addr + o.size);
                if (!(o.tls() && o.nobits())) mend = std::max(mend, o.addr + o.size);
            }
            if (g == 4) mend = std::max(mend, relro_end);
            phdr(PT_LOAD, g == 2 ? PF_R | PF_X : g >= 4 ? PF_R | PF_W : PF_R, start, fend - start, mend - start, seg_align);
        }
        if (has_dynamic) phsec(PT_DYNAMIC, PF_R | PF_W, sec(".dynamic"));
        for (u32 i : order) if (os[i].type == SHT_NOTE && os[i].alloc()) phsec(PT_NOTE, PF_R, os[i]);
        if (tls) {
            u64 fend = c.tls_start;
            for (u32 i : order) if (os[i].tls() && !os[i].nobits()) fend = os[i].addr + os[i].size;
            phdr(PT_TLS, PF_R, c.tls_start, fend - c.tls_start, tls_end - c.tls_start, tls_align);
        }
        if (eh_hdr) phsec(PT_GNU_EH_FRAME, PF_R, sec(".eh_frame_hdr"));
        ph.push_back(Elf64_Phdr{PT_GNU_STACK, (u32)(PF_R | PF_W | (cfg.exec_stack ? PF_X : 0)), 0, 0, 0, 0, 0, 16});
        for (u32 i : order) if (os[i].rank / 10 == 4) {
            u64 s = os[i].addr & ~(page - 1);
            phdr(PT_GNU_RELRO, PF_R, s, std::min(alloc_end + base, relro_end) - s, relro_end - s, 1);
            break;
        }
        while (ph.size() < nph) ph.push_back(Elf64_Phdr{PT_NULL, 0, 0, 0, 0, 0, 0, 0});
        if (ph.size() > nph) throw LinkError("internal error: program headers do not fit");

        // Section headers
        shdr.assign(order.size() + 1, Elf64_Shdr{});
        for (u32 k = 0; k < order.size(); k++) {
            const OutSec& o = os[order[k]];
            u32 link = o.link.empty() ? 0 : (u32)sec(o.link.c_str()).shndx;
            shdr[k + 1] = Elf64_Shdr{name_at[order[k]], o.type, o.flags, o.addr, o.off, o.size, link, o.info, o.align, o.entsize};
        }

        // Tell the kernels where everything went.
        std::vector<u64> addr(os.size()), foff(os.size()); std::vector<u32> idx(os.size());
        for (size_t i = 0; i < os.size(); i++) { addr[i] = os[i].addr; foff[i] = os[i].off; idx[i] = os[i].shndx; }
        c.osec_addr = upload(addr); c.osec_foff = upload(foff); c.osec_shndx = upload(idx);
        std::vector<u64> pa, pf;
        for (const auto& p : pools) { pa.push_back(os[p.osec].addr + p.off); pf.push_back(os[p.osec].off + p.off); }
        c.pool_addr = upload(pa); c.pool_foff = upload(pf);
        auto pos = [&](const char* n, u64* a, u64* f) { int i = find(n); if (i < 0) return; if (a) *a = os[i].addr; if (f) *f = os[i].off; };
        if (eh >= 0) { c.eh_addr = os[eh].addr; c.eh_foff = os[eh].off; }
        pos(".got", &c.got_addr, &c.got_foff); pos(".plt", &c.plt_addr, &c.plt_foff);
        pos(".rela.dyn", nullptr, &c.rela_foff); pos(".rela.plt", nullptr, &c.relaplt_foff);
        pos(".dynsym", nullptr, &c.dynsym_foff); pos(".dynstr", nullptr, &c.dynstr_foff); pos(".gnu.hash", nullptr, &c.hash_foff);
        pos(".symtab", nullptr, &c.symtab_foff); pos(".strtab", nullptr, &c.strtab_foff); pos(".eh_frame_hdr", &c.ehhdr_addr, &c.ehhdr_foff);
        int b = find(".bss"), tb = find(".tbss");
        c.common_base = os[b].addr + common_off; c.copy_base = os[b].addr + copy_off; c.bss_shndx = os[b].shndx;
        if (tb >= 0) { c.tcommon_base = os[tb].addr + tcommon_off; c.tbss_shndx = os[tb].shndx; }
        c.ver_map = upload(ver_map);
        claimed(mem_end);
        run(k_values, c.NS);
        run(k_get_value, qs.size());
        qs = download(c.q, qs.size());
    }
    std::vector<Elf64_Shdr> shdr;

    void claimed(u64 mem_end) {
        auto set = [&](const std::string& n, u64 v, const OutSec& s) { auto it = qindex.find(n); if (it != qindex.end()) { qs[it->second].value = v; qs[it->second].shndx = s.shndx; } };
        const OutSec& first = os[order[0]], &bss = os[find(".bss")], &got = os[find(".got")];
        qs = download(c.q, qs.size());
        for (const char* n : {"__ehdr_start", "__executable_start"}) set(n, c.img_base, first);
        for (const char* n : {"_edata", "edata", "__bss_start"}) set(n, bss.addr, bss);
        for (const char* n : {"_end", "end"}) set(n, mem_end, bss);
        int t = find(".text");
        for (const char* n : {"_etext", "etext", "__etext"}) set(n, t >= 0 ? os[t].addr + os[t].size : c.img_base, t >= 0 ? os[t] : first);
        for (const char* n : {"init_array", "fini_array", "preinit_array"}) {
            int i = find((std::string(".") + n).c_str());
            const OutSec& o = i >= 0 ? os[i] : got; // both ends equal: an empty list
            set(std::string("__") + n + "_start", o.addr, o); set(std::string("__") + n + "_end", i >= 0 ? o.addr + o.size : o.addr, o);
        }
        // A static program applies its IRELATIVE relocations itself, between these
        // two marks. In a position-independent one the normal relocation pass does it.
        int rp = find(".rela.plt");
        const OutSec& r = rp >= 0 && !c.dynamic && !cfg.pie ? os[rp] : got;
        set("__rela_iplt_start", r.addr, r); set("__rela_iplt_end", &r == &got ? r.addr : r.addr + r.size, r);
        set("_GLOBAL_OFFSET_TABLE_", got.addr, got);
        int d = find(".dynamic"), h = find(".eh_frame_hdr");
        if (d >= 0) set("_DYNAMIC", os[d].addr, os[d]);
        if (h >= 0) set("__GNU_EH_FRAME_HDR", os[h].addr, os[h]);
        // Code adds x@dtpoff to this one, and those offsets become relative to the thread pointer.
        for (u32 i : order) if (os[i].tls()) { set("_TLS_MODULE_BASE_", c.tp, os[i]); break; }
        for (const auto& o : os) if (c_name(o.name)) { set("__start_" + o.name, o.addr, o); set("__stop_" + o.name, o.addr + o.size, o); }
        for (const auto& x : cfg.defsym) { auto& q = qs[qindex[x.first]]; q.value = x.second; q.shndx = SHN_ABS; }
        LK_CHECK(cudaMemcpy(c.q, qs.data(), qs.size() * sizeof(QSym), cudaMemcpyHostToDevice));
        run(k_set_claimed, qs.size());
    }

    // ---- 8. Contents ----
    void patch(u64 off, const void* p, size_t n) { if (n) LK_CHECK(cudaMemcpy(c.img + off, p, n, cudaMemcpyHostToDevice)); }
    void contents() {
        // Without any library version there is no .gnu.version; those writes land behind the file.
        u64 spare = align_up(2ull * (1 + c.nimp + c.nexp), 1024);
        c.img = dev<u8>(align_up(c.img_size, 1024) + spare);
        LK_CHECK(cudaMemsetAsync(c.img, 0, align_up(c.img_size, 1024) + spare));
        // .init is code that runs from one input section into the next, so gaps must be no-ops.
        for (const auto& o : os) if (o.flags & SHF_EXECINSTR && o.size) LK_CHECK(cudaMemsetAsync(c.img + o.off, 0x90, o.size));
        c.flag = dev<u32>(c.S + 1ull); c.scan = dev<u32>(std::max<u64>(c.S + 1ull, 64));
        run(k_copy_count, c.S + 1ull);
        scan(c.flag, c.scan, c.S + 1ull);
        u32 blocks = download(c.scan + c.S, 1)[0];
        if (blocks) { k_copy_sections<<<blocks, LK_BLOCK>>>(c, c.S + 1); LK_CHECK(cudaGetLastError()); }
        run(k_flip_ctors, c.S);
        run(k_copy_pieces, c.P); run(k_copy_eh, c.nrec);
        run(k_apply_relocs, c.R);
        run(k_write_slots, c.NS);
        run(k_write_copies, c.ncopy_groups);
        int vs = find(".gnu.version");
        c.versym_foff = vs >= 0 ? os[vs].off : align_up(c.img_size, 1024);
        if (c.dynamic || !cfg.strip_all) run(k_write_syms, c.NS);
        bool has_dynamic = c.dynamic || cfg.pie;
        if (has_dynamic) {
            u32 h[4] = {c.nbuckets, 1 + c.nimp, c.bloom_words, 26};
            patch(c.hash_foff, h, sizeof h);
            run(k_write_hash, c.nexp);
        }
        if (eh >= 0 && cfg.eh_frame_hdr) {
            c.h_key = dev<u32>(c.nrec); c.h_val = dev<u32>(c.nrec);
            zero_count(CN_UNDEF);
            run(k_eh_table, c.nrec);
            if (c.nrec) sort(c.h_key, c.h_val, c.nrec);
            bool table = !counts()[CN_UNDEF];
            // Without a table the unwinder walks .eh_frame instead.
            struct { u8 v, ptr, cnt, tab; i32 eh; u32 n; } h{1, 0x1b, (u8)(table ? 0x03 : 0xff), (u8)(table ? 0x3b : 0xff), (i32)(c.eh_addr - (c.ehhdr_addr + 4)), nfde};
            patch(c.ehhdr_foff, &h, sizeof h);
            if (table) run(k_write_eh_table, nfde);
        }
        counts();
        headers(has_dynamic);
        if (cfg.build_id) {
            c.scan = dev_fill<u32>(6, 0);
            run(k_build_id, (c.img_size + 1023) / 1024);
            struct { u32 n, d, t; char name[4]; u8 id[24]; } note{4, 20, 3, {'G', 'N', 'U', 0}, {}};
            auto id = download(c.scan, 6);
            memcpy(note.id, id.data(), 20);
            patch(os[find(".note.gnu.build-id")].off, &note, 36);
        }
    }
    u64 query(const std::string& n) const { const QSym& q = qs[qindex.at(n)]; return q.kind == K_SEC || q.kind == K_LINKER || q.kind == K_ABS ? q.value : 0; }

    void headers(bool has_dynamic) {
        Elf64_Ehdr eh{};
        memcpy(eh.e_ident, ELFMAG, SELFMAG);
        eh.e_ident[EI_CLASS] = ELFCLASS64; eh.e_ident[EI_DATA] = ELFDATA2LSB; eh.e_ident[EI_VERSION] = EV_CURRENT;
        // Only the GNU/Linux ABI has IFUNC and unique symbols; static programs declare it.
        eh.e_ident[EI_OSABI] = c.niplt ? ELFOSABI_GNU : ELFOSABI_NONE;
        eh.e_type = cfg.pie ? ET_DYN : ET_EXEC; eh.e_machine = EM_X86_64; eh.e_version = EV_CURRENT;
        eh.e_entry = query(cfg.entry);
        if (!eh.e_entry) throw LinkError("undefined entry symbol `" + cfg.entry + "'");
        eh.e_phoff = 64; eh.e_shoff = shoff; eh.e_ehsize = 64; eh.e_phentsize = 56; eh.e_phnum = (u16)ph.size(); eh.e_shentsize = 64;
        eh.e_shnum = (u16)shdr.size(); eh.e_shstrndx = (u16)os[find(".shstrtab")].shndx;
        std::vector<u8> top(64 + 56 * ph.size());
        memcpy(top.data(), &eh, 64); memcpy(top.data() + 64, ph.data(), 56 * ph.size());
        patch(0, top.data(), top.size());
        patch(shoff, shdr.data(), 64 * shdr.size());
        patch(os[find(".shstrtab")].off, shstr.data(), shstr.size());
        if (c.dynamic) {
            patch(os[find(".interp")].off, cfg.interp.c_str(), cfg.interp.size() + 1);
            patch(c.dynstr_foff + 1 + tsize.v[TC_DYNSTR], dynstr_tail.data(), dynstr_tail.size());
            if (nverneed) patch(os[find(".gnu.version_r")].off, verneed.data(), verneed.size());
        }
        if (!has_dynamic) return;
        const OutSec& ds = os[find(".dynamic")];
        patch(c.got_foff, &ds.addr, 8);
        auto put = [&](i64 tag, u64 v) { dyn.push_back(Elf64_Dyn{tag, {v}}); };
        auto range = [&](const char* n, i64 tag, i64 size_tag) { int i = find(n); if (i >= 0 && os[i].size) { put(tag, os[i].addr); put(size_tag, os[i].size); } };
        for (u32 s : needed_at) put(DT_NEEDED, s);
        if (rpath_at) put(cfg.rpath_old_tag ? DT_RPATH : DT_RUNPATH, rpath_at);
        if (u64 v = query("_init")) put(DT_INIT, v);
        if (u64 v = query("_fini")) put(DT_FINI, v);
        range(".preinit_array", DT_PREINIT_ARRAY, DT_PREINIT_ARRAYSZ);
        range(".init_array", DT_INIT_ARRAY, DT_INIT_ARRAYSZ);
        range(".fini_array", DT_FINI_ARRAY, DT_FINI_ARRAYSZ);
        put(DT_GNU_HASH, os[find(".gnu.hash")].addr); put(DT_STRTAB, os[find(".dynstr")].addr); put(DT_SYMTAB, os[find(".dynsym")].addr);
        put(DT_STRSZ, os[find(".dynstr")].size); put(DT_SYMENT, 24); put(DT_DEBUG, 0); put(DT_PLTGOT, c.got_addr);
        if (int i = find(".rela.plt"); i >= 0) { put(DT_PLTRELSZ, os[i].size); put(DT_PLTREL, DT_RELA); put(DT_JMPREL, os[i].addr); }
        if (int i = find(".rela.dyn"); i >= 0) { put(DT_RELA, os[i].addr); put(DT_RELASZ, os[i].size); put(DT_RELAENT, 24); if (c.nrelative) put(DT_RELACOUNT, c.nrelative); }
        if (textrel) put(DT_TEXTREL, 0);
        // Everything is bound at start-up, so the whole GOT can become read-only.
        put(DT_FLAGS, DF_BIND_NOW | (textrel ? DF_TEXTREL : 0)); put(DT_FLAGS_1, DF_1_NOW | (cfg.pie ? DF_1_PIE : 0));
        if (nverneed) { put(DT_VERNEED, os[find(".gnu.version_r")].addr); put(DT_VERNEEDNUM, nverneed); put(DT_VERSYM, os[find(".gnu.version")].addr); }
        put(DT_NULL, 0);
        if (dyn.size() * 16 > ds.size) throw LinkError("internal error: .dynamic does not fit");
        patch(ds.off, dyn.data(), dyn.size() * 16);
    }

    // ---- 9. The file ----
    void write_file() {
        struct stat st;
        bool special = !::stat(cfg.out.c_str(), &st) && !S_ISREG(st.st_mode);
        // Written under another name first, so a failure never leaves half a program,
        // and a running copy of the old one is not disturbed.
        std::string tmp = special ? cfg.out : cfg.out + ".tmp" + std::to_string(::getpid());
        int fd = ::open(tmp.c_str(), special ? O_WRONLY | O_CLOEXEC : O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0777);
        if (fd < 0) throw LinkError("cannot write " + tmp + ": " + strerror(errno));
        cudaEvent_t done[2];
        try {
            g_pool.need_stage(c.img_size);
            for (auto& e : done) LK_CHECK(cudaEventCreate(&e));
            size_t cap = g_pool.stage_cap, n = (c.img_size + cap - 1) / cap;
            auto fetch = [&](size_t k) {
                LK_CHECK(cudaMemcpyAsync(g_pool.stage[k & 1], c.img + k * cap, std::min<size_t>(cap, c.img_size - k * cap), cudaMemcpyDeviceToHost));
                LK_CHECK(cudaEventRecord(done[k & 1]));
            };
            fetch(0);
            for (size_t k = 0; k < n; k++) {
                if (k + 1 < n) fetch(k + 1);
                LK_CHECK(cudaEventSynchronize(done[k & 1]));
                size_t len = std::min<size_t>(cap, c.img_size - k * cap);
                for (size_t w = 0; w < len;) {
                    ssize_t r = ::write(fd, g_pool.stage[k & 1] + w, len - w);
                    if (r < 0 && errno == EINTR) continue;
                    if (r <= 0) throw LinkError("cannot write " + tmp + ": " + strerror(errno));
                    w += (size_t)r;
                }
            }
            for (auto& e : done) cudaEventDestroy(e);
            if (::close(fd)) { fd = -1; throw LinkError("cannot write " + tmp + ": " + strerror(errno)); }
            fd = -1;
            if (!special && ::rename(tmp.c_str(), cfg.out.c_str())) throw LinkError("cannot write " + cfg.out + ": " + strerror(errno));
        } catch (...) {
            cudaDeviceSynchronize();
            if (fd >= 0) ::close(fd);
            if (!special) ::unlink(tmp.c_str());
            throw;
        }
    }

public:
    explicit GpuLink(LinkInputs& i) : in(i), cfg(i.cfg) { last = std::chrono::steady_clock::now(); }
    void link() {
        c.pie = cfg.pie; c.dynamic = !cfg.is_static; c.relax = cfg.relax; c.export_all = cfg.export_dynamic; c.allow_multiple = cfg.allow_multiple;
        c.strip_debug = cfg.strip_debug || cfg.strip_all; c.allow_undefined = cfg.allow_undefined;
        load_files(); step("read input");
        intern(); step("number names");
        resolve(); step("resolve symbols");
        sections(); step("lay out sections");
        eh_frame(); step(".eh_frame");
        linker_symbols();
        relocations(); step("scan relocations");
        layout(); step("addresses");
        contents(); step("contents");
        write_file(); step("write file");
        if (cfg.profile) {
            size_t work = 0;
            for (const auto& k : g_pool.chunks) work += k.cap;
            fprintf(stderr, "link: %zu files (%u linked), %u global symbols, %u names, %u sections, %u relocations, %u string pieces, %.1f MB out; GPU memory: %.0f MB input, %.0f MB work\n",
                    files.size(), c.nlive, c.G, c.N, c.S, c.R, c.P, c.img_size / 1e6, g_pool.blob_cap / 1e6, work / 1e6);
            for (const auto& t : times) fprintf(stderr, "  %-18s %7.2f ms\n", t.first.c_str(), t.second);
        }
    }
};

// An object that only refers to the names given with -u, so that archives are searched for them.
static std::vector<u8> undefined_object(const std::vector<std::string>& names) {
    std::string str(1, '\0'), shs("\0.symtab\0.strtab\0", 17);
    std::vector<Elf64_Sym> sym(1);
    for (const auto& n : names) { Elf64_Sym s{}; s.st_name = (u32)str.size(); s.st_info = ELF64_ST_INFO(STB_GLOBAL, STT_NOTYPE); sym.push_back(s); str.append(n.c_str(), n.size() + 1); }
    while ((str.size() + shs.size()) & 7) shs += '\0';
    size_t so = 64, sto = so + 24 * sym.size(), sho = sto + str.size(), hdr = sho + shs.size();
    Elf64_Ehdr eh{}; memcpy(eh.e_ident, ELFMAG, SELFMAG);
    eh.e_ident[EI_CLASS] = ELFCLASS64; eh.e_ident[EI_DATA] = ELFDATA2LSB; eh.e_ident[EI_VERSION] = EV_CURRENT;
    eh.e_type = ET_REL; eh.e_machine = EM_X86_64; eh.e_version = EV_CURRENT; eh.e_shoff = hdr; eh.e_ehsize = 64; eh.e_shentsize = 64; eh.e_shnum = 4; eh.e_shstrndx = 3;
    Elf64_Shdr sh[4] = {};
    sh[1] = Elf64_Shdr{1, SHT_SYMTAB, 0, 0, so, 24 * sym.size(), 2, 1, 8, 24};
    sh[2] = Elf64_Shdr{9, SHT_STRTAB, 0, 0, sto, str.size(), 0, 0, 1, 0};
    sh[3] = Elf64_Shdr{9, SHT_STRTAB, 0, 0, sho, shs.size(), 0, 0, 1, 0};
    std::vector<u8> o(hdr + sizeof sh);
    memcpy(o.data(), &eh, 64); memcpy(o.data() + so, sym.data(), 24 * sym.size()); memcpy(o.data() + sto, str.data(), str.size());
    memcpy(o.data() + sho, shs.data(), shs.size()); memcpy(o.data() + hdr, sh, sizeof sh);
    return o;
}

int gpu_link(const std::vector<std::string>& args, const std::vector<GpuLinkMemObject>& mem_objects) {
    int rc = 0;
    try {
        auto t0 = std::chrono::steady_clock::now();
        LinkInputs in(args, mem_objects);
        in.cfg.profile = getenv("GPUCC_LINK_PROFILE") != nullptr;
        std::vector<u8> undef;
        if (!in.cfg.undefined.empty()) {
            undef = undefined_object(in.cfg.undefined);
            LinkInput x; x.path = "-u"; x.data = undef.data(); x.size = (u32)undef.size();
            in.inputs.push_back(x);
        }
        if (in.cfg.profile) fprintf(stderr, "link: options and libraries %.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        GpuLink(in).link();
    } catch (const std::exception& e) {
        fflush(stdout);
        // One prefix per line keeps messages easy to search for.
        std::string s = e.what();
        for (size_t p = 0; p <= s.size();) { size_t q = std::min(s.find('\n', p), s.size()); fprintf(stderr, "gpucc: link: %s\n", s.substr(p, q - p).c_str()); p = q + 1; }
        rc = 1;
    }
    cudaDeviceSynchronize();
    g_pool.reset();
    return rc;
}
