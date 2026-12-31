#include "frontend_api.hpp"
#include "gpu_preprocess.hpp"
#include "gpu_lexer.hpp"
#include "gpu_struct_index.hpp"
#include <unordered_map>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// Sets the bit of each file whose preprocessed text has UNIT_MARK in it.
__global__ void k_find_unit_marks(const char* __restrict__ d_src, uint32_t size, const TuDesc* __restrict__ d_tus, uint32_t num_tus, uint32_t* __restrict__ d_found) {
    static constexpr char MARK[] = UNIT_MARK;
    static constexpr uint32_t LEN = sizeof(MARK) - 1u;
    const uint32_t* words = (const uint32_t*)d_src;
    for (uint32_t w = blockIdx.x * blockDim.x + threadIdx.x; w < size / 4u; w += gridDim.x * blockDim.x) {
        const uint32_t v = words[w];
        for (uint32_t k = 0; k < 4u; k++) { // the mark can start up to 3 bytes before a word
            const uint32_t part = (uint8_t)MARK[k] | (uint32_t)(uint8_t)MARK[k + 1u] << 8 | (uint32_t)(uint8_t)MARK[k + 2u] << 16 | (uint32_t)(uint8_t)MARK[k + 3u] << 24;
            if (v != part || w * 4u < k || w * 4u - k + LEN > size) continue;
            const uint32_t at = w * 4u - k;
            bool same = true;
            for (uint32_t i = 0; i < LEN && same; i++) same = d_src[at + i] == MARK[i];
            if (!same) continue;
            for (uint32_t t = 0; t < num_tus; t++) if (at >= d_tus[t].pp_off && at < d_tus[t].pp_off + d_tus[t].pp_len) atomicOr(&d_found[t / 32u], 1u << (t % 32u));
        }
    }
}
std::vector<uint32_t> gpu_find_unit_marks(const TokenStreamSoA& ts, const TuDesc* d_tus, uint32_t num_tus) {
    std::vector<uint32_t> found((num_tus + 31u) / 32u);
    static uint32_t* d_found = nullptr;
    static size_t cap = 0;
    if (found.size() > cap) { if (d_found) hipFree(d_found); cap = found.size() + 32u; HIP_CHECK(hipMalloc(&d_found, cap * 4u)); }
    HIP_CHECK(hipMemsetAsync(d_found, 0, found.size() * 4u));
    k_find_unit_marks<<<1024, 256>>>(ts.d_src, ts.src_size, d_tus, num_tus, d_found);
    HIP_CHECK(hipMemcpy(found.data(), d_found, found.size() * 4u, hipMemcpyDeviceToHost));
    return found;
}

void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id)
{
    bool tr = (getenv("HIP_CC_TRACE") != nullptr);
    if (tr) { fprintf(stderr, "[TRACE] PP start (tus=%u)\n", num_tus); fflush(stderr); }
    run_gpu_preprocessor(vfs, d_tus, num_tus, ts, prof.gpu_preprocess_ms, false, d_tu_pch_id);
    prof.total_pp_bytes = ts.src_size;
    if (const char* path = getenv("HIP_CC_DUMP_PP")) { // the preprocessed text of the whole batch, for debugging
        std::vector<char> text(ts.src_size);
        HIP_CHECK(hipMemcpy(text.data(), ts.d_src, ts.src_size, hipMemcpyDeviceToHost));
        for (char& c : text) if (c == PP_PAINT || c == PP_SEP || c == '\0') c = ' ';
        if (FILE* f = fopen(path, "w")) { fwrite(text.data(), 1, text.size(), f); fclose(f); }
    }
    if (tr) { fprintf(stderr, "[TRACE] PP done (%.2fms, pp_bytes=%u)\n", prof.gpu_preprocess_ms, ts.src_size); fflush(stderr); }
    run_gpu_data_parallel_lexer(ts, d_tus, num_tus, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, g_pp_cache.unsigned_char, g_pp_cache.short_wchar, g_pp_cache.report.lex_err);
    if (tr) { fprintf(stderr, "[TRACE] Lex done (dfa=%.2fms tok=%.2fms tokens=%u)\n", prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, ts.total_tokens); fflush(stderr); }
    run_gpu_structural_indexer(ts, d_tus, num_tus, prof.gpu_struct_idx_ms);
    prof.total_tokens = ts.total_tokens;
    if (tr) { fprintf(stderr, "[TRACE] Idx done (%.2fms)\n", prof.gpu_struct_idx_ms); fflush(stderr); }
}

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms)
{
    double m_pp = 0, m_dfa = 0, m_tok = 0, m_idx = 0;
    run_gpu_preprocessor(vfs, d_pch_tus, num_pchs, pch_ts, m_pp, true, nullptr);
    run_gpu_data_parallel_lexer(pch_ts, d_pch_tus, num_pchs, m_dfa, m_tok, g_pp_cache.unsigned_char, g_pp_cache.short_wchar, g_pp_cache.report.lex_err);
    // Each file that uses a shared header with an error or a #warning in it has to show that itself.
    const GpuPpCache::Report& R = g_pp_cache.report;
    uint32_t bad = 0;
    for (const PpNote& n : R.notes) if (n.code != PPN_HAS_INCLUDE) bad |= 1u << n.tu;
    for (uint32_t t = 0; t < R.exp_err.size(); t++) if (R.exp_err[t] != ~0ULL) bad |= 1u << t;
    if (!R.lex_err.empty()) bad = ~0u;
    if (g_pp_cache.units) bad |= gpu_find_unit_marks(pch_ts, d_pch_tus, num_pchs)[0];
    g_pp_cache.bad_pchs = bad;
    run_gpu_structural_indexer(pch_ts, d_pch_tus, num_pchs, m_idx);
    out_ms = m_pp + m_dfa + m_tok + m_idx;
}

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0) return;
    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    HIP_CHECK(hipMalloc(&d_ptus, sizeof(TuDesc) * K));
    HIP_CHECK(hipMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, hipMemcpyHostToDevice));
    run_gpu_pp_refresh_pch_states(vfs, d_ptus, K, out_ms);
    hipFree(d_ptus);
}

void gpu_frontend_invalidate_pp_cache() {
    pp_invalidate_cache();
}

void gpu_frontend_release_cache() {
    pp_release_cache();
    lex_release_cache();
    idx_release_cache();
}

uint32_t gpu_frontend_bad_pchs() { return g_pp_cache.bad_pchs; }

void gpu_frontend_set_options(const FrontendOptions& o) { g_pp_cache.unsigned_char = o.unsigned_char; g_pp_cache.assembler = o.assembler; g_pp_cache.short_wchar = o.short_wchar; g_pp_cache.units = o.units; }

namespace {
// Text and tables of the last run, read back for a message.
struct ReportReader {
    const GpuVfs& vfs;
    GpuPpCache&   C = g_pp_cache;
    std::vector<uint32_t> cout_off;
    std::vector<uint32_t> tu_off;

    std::string bytes(const char* d, size_t n) const {
        std::string s(n, '\0');
        if (n) HIP_CHECK(hipMemcpy(&s[0], d, n, hipMemcpyDeviceToHost));
        return s;
    }
    // The name of a PpChunk::file_id.
    std::string file(int32_t id) const {
        if (id <= -2) {
            const uint32_t at = (uint32_t)(-2 - id);
            const std::string s = bytes(vfs.d_data + at, std::min(4096u, vfs.data_size - at));
            return s.substr(0, s.find('"'));
        }
        if (id < 0 || id >= (int32_t)vfs.num_files) return "<command-line>";
        VfsFileEntry e;
        HIP_CHECK(hipMemcpy(&e, vfs.d_files + id, sizeof(e), hipMemcpyDeviceToHost));
        return bytes(vfs.d_paths + (e.path_hash >> 32), (uint32_t)e.path_hash);
    }
    // The first line of a directive, without the spaces around it.
    std::string directive(uint32_t off, uint32_t len) const {
        std::string s = bytes(vfs.d_data + off, std::min(len, 4096u));
        s = s.substr(0, s.find('\n'));
        const size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
        return a == std::string::npos ? "" : s.substr(a, b - a + 1);
    }
    PpChunk chunk(uint32_t cid) const {
        PpChunk c;
        HIP_CHECK(hipMemcpy(&c, (const PpChunk*)C.flat_chunks.ptr + cid, sizeof(c), hipMemcpyDeviceToHost));
        return c;
    }
    std::string macro(uint32_t def) const {
        if (def >= C.num_vmd_defs) return "?";
        VfsMacroDef d;
        HIP_CHECK(hipMemcpy(&d, (const VfsMacroDef*)C.vmd_defs.ptr + def, sizeof(d), hipMemcpyDeviceToHost));
        return bytes((const char*)C.vmd_text.ptr + d.name_off, d.name_len);
    }
    FrontendDiag from_note(const PpNote& n) const {
        FrontendDiag d{n.tu, n.code != PPN_WARNING, file(n.file_id), n.line, PP_MESSAGES[n.code]};
        const std::string text = n.len ? directive(n.off, n.len) : "";
        if (n.code == PPE_INCLUDE) d.text = std::string(n.name, n.name_len) + ": No such file or directory";
        else if (n.code == PPE_ERROR || n.code == PPN_WARNING) d.text = text;
        else if (!text.empty()) d.text += " " + text;
        if (n.code == PPE_OPEN_COMMENT && n.file_id >= 0) { // look for its start
            VfsFileEntry e;
            HIP_CHECK(hipMemcpy(&e, vfs.d_files + n.file_id, sizeof(e), hipMemcpyDeviceToHost));
            const std::string s = bytes(vfs.d_data + e.data_off, e.data_len);
            const size_t end = s.rfind("*/"), at = s.find("/*", end == std::string::npos ? 0 : end);
            d.line = 1 + (uint32_t)std::count(s.begin(), s.begin() + (long)std::min(at, s.size()), '\n');
        }
        return d;
    }
    // The file and line of a place in the preprocessed text.
    void locate(uint32_t off, FrontendDiag& d) {
        const uint32_t n = C.report.total_chunks;
        if (cout_off.empty()) {
            cout_off.resize(n + 1);
            tu_off.resize(C.report.num_tus + 1);
            HIP_CHECK(hipMemcpy(cout_off.data(), C.cout_off.ptr, sizeof(uint32_t) * (n + 1), hipMemcpyDeviceToHost));
            HIP_CHECK(hipMemcpy(tu_off.data(), C.tu_coff_final.ptr, sizeof(uint32_t) * tu_off.size(), hipMemcpyDeviceToHost));
        }
        const uint32_t cid = (uint32_t)(std::upper_bound(cout_off.begin(), cout_off.end(), off) - cout_off.begin()) - 1u;
        const PpChunk c = chunk(cid);
        d.tu   = c.tu_id;
        d.file = file(c.file_id);
        const std::string before = bytes(C.report.d_text + cout_off[cid], off - cout_off[cid]);
        d.line = c.line_start + (uint32_t)std::count(before.begin(), before.end(), '\n');
    }
};
}

FrontendReport gpu_frontend_report(const GpuVfs& vfs) {
    GpuPpCache& C = g_pp_cache;
    const GpuPpCache::Report& R = C.report;
    FrontendReport out;
    ReportReader rd{vfs};
    std::vector<bool> stopped(R.num_tus, false); // a missing header or the like: what follows is not reliable
    for (const PpNote& n : C.tmpl_notes) for (uint32_t t = 0; t < R.num_tus; t++) {
        PpNote m = n;
        m.tu = t;
        if (n.code == PPN_HAS_INCLUDE) continue;
        out.diags.push_back(rd.from_note(m));
    }
    std::vector<const std::vector<PpNote>*> lists = {&C.tmpl_notes, &R.notes};
    for (const auto* l : lists) for (const PpNote& n : *l) {
        if (n.code != PPE_INCLUDE && n.code != PPN_HAS_INCLUDE) continue;
        if (n.file_id < 0) continue;
        VfsFileEntry e;
        HIP_CHECK(hipMemcpy(&e, vfs.d_files + n.file_id, sizeof(e), hipMemcpyDeviceToHost));
        out.missing.push_back({n.tu, rd.bytes(vfs.d_paths + e.path_off, e.path_len), e.include_dir_id,
                               std::string(n.name, n.name_len), n.quoted != 0, n.next != 0, n.code == PPE_INCLUDE});
    }
    for (uint32_t t = 0; t < R.exp_err.size(); t++) {
        const unsigned long long k = R.exp_err[t];
        if (k == ~0ULL) continue;
        const uint32_t cid = (uint32_t)(k >> 32);
        const int32_t code = (int32_t)((k >> 26) & 63u);
        uint64_t def = 0;
        HIP_CHECK(hipMemcpy(&def, (const uint64_t*)C.stage_off.ptr + cid, sizeof(def), hipMemcpyDeviceToHost));
        FrontendDiag d{t, true, rd.file(rd.chunk(cid).file_id), (uint32_t)(k & 0x3FFFFFFu), PP_MESSAGES[code]};
        if (code == PPE_OPEN_CALL || code == PPE_FEW_ARGS || code == PPE_MANY_ARGS || code == PPE_DEFINE || code == PPE_PASTE) d.text += " \"" + rd.macro((uint32_t)def) + "\"";
        if (!d.line) d.line = rd.chunk(cid).line_start;
        out.diags.push_back(d);
        stopped[t] = true;
    }
    for (const PpNote& n : R.notes) if (n.code != PPN_HAS_INCLUDE) out.diags.push_back(rd.from_note(n));
    if (!R.lex_err.empty()) {
        std::vector<uint2> errs = R.lex_err;
        std::sort(errs.begin(), errs.end(), [](uint2 a, uint2 b) { return a.x < b.x; });
        std::vector<uint32_t> shown(R.num_tus, 0u);
        for (const uint2& e : errs) {
            FrontendDiag d{0, true, "", 0, PP_MESSAGES[e.y]};
            rd.locate(e.x, d);
            if (stopped[d.tu] || shown[d.tu]++ >= 10u) continue;
            if (e.y != PPE_OPEN_STR && e.y != PPE_OPEN_CHR && e.y != PPE_EMPTY_CHR) {
                std::string t = rd.bytes(R.d_text + e.x, 40);
                size_t k = e.y == PPE_STRAY ? 1 : 0;
                while (e.y != PPE_STRAY && k < t.size() && (pp_is_name_cont((unsigned char)t[k]) || t[k] == '.')) k++;
                d.text += " '" + t.substr(0, k) + "'";
            }
            out.diags.push_back(d);
        }
    }
    return out;
}

std::vector<std::vector<int32_t>> gpu_frontend_included_files(uint32_t num_tus) {
    GpuPpCache& C = g_pp_cache;
    const uint32_t words = C.tmpl_once_words;
    std::vector<uint32_t> seen((size_t)num_tus * words);
    HIP_CHECK(hipMemcpy(seen.data(), C.all_seen.ptr, seen.size() * sizeof(uint32_t), hipMemcpyDeviceToHost));
    std::vector<PpTuState> st(num_tus);
    HIP_CHECK(hipMemcpy(st.data(), C.states.ptr, sizeof(PpTuState) * num_tus, hipMemcpyDeviceToHost));
    std::vector<std::vector<int32_t>> out(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        out[t].push_back(st[t].base_fid);
        for (uint32_t f = 0; f < words * 32u; f++)
            if (((seen[(size_t)t * words + f / 32u] >> (f % 32u)) & 1u) && (int32_t)f != st[t].base_fid) out[t].push_back((int32_t)f);
    }
    return out;
}

std::string gpu_frontend_location(const GpuVfs& vfs, const TokenStreamSoA& ts, uint32_t src_off) {
    GpuPpCache& C = g_pp_cache;
    const uint32_t n = C.report.total_chunks;
    std::vector<uint32_t> off(n + 1);
    HIP_CHECK(hipMemcpy(off.data(), C.cout_off.ptr, sizeof(uint32_t) * (n + 1), hipMemcpyDeviceToHost));
    const uint32_t c = (uint32_t)(std::upper_bound(off.begin(), off.end(), src_off) - off.begin());
    if (c == 0 || c > n) return "";
    PpChunk k;
    HIP_CHECK(hipMemcpy(&k, (const PpChunk*)C.flat_chunks.ptr + (c - 1), sizeof(k), hipMemcpyDeviceToHost));
    const ReportReader rd{vfs};
    const std::string text = rd.bytes(ts.d_src + off[c - 1], src_off - off[c - 1]);
    return rd.file(k.file_id) + ":" + std::to_string(k.line_start + std::count(text.begin(), text.end(), '\n'));
}

// The two bytes in front of each chunk, the nearer one in the low half. Zero for a chunk without two.
__global__ void k_bytes_before(const char* __restrict__ d_data, uint32_t size, const PpChunk* __restrict__ d_chunks, uint32_t n, uint16_t* __restrict__ d_out) {
    for (uint32_t c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        const uint32_t at = d_chunks[c].src_off;
        d_out[c] = at >= 2u && at <= size ? (uint16_t)((uint8_t)d_data[at - 1u] | (uint8_t)d_data[at - 2u] << 8) : (uint16_t)0u;
    }
}

// The first of the marks PP_PAINT, PP_SEP and ASM_DOLLAR in p[i, n), or n.
static uint32_t next_text_mark(const char* p, uint32_t i, uint32_t n) {
    static_assert(PP_PAINT <= 4 && PP_SEP <= 4 && ASM_DOLLAR <= 4, "the marks are the smallest characters");
#if defined(__AVX2__)
    const __m256i four = _mm256_set1_epi8(4);
    for (; i + 32u <= n; i += 32u) {
        const __m256i v = _mm256_loadu_si256((const __m256i*)(p + i));
        const uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_min_epu8(v, four), v));
        if (m) { i += (uint32_t)__builtin_ctz(m); break; }
    }
#endif
    while (i < n && p[i] != PP_PAINT && p[i] != PP_SEP && p[i] != ASM_DOLLAR) i++;
    return i;
}

void gpu_run_preprocess_only(const GpuVfs& vfs, TuDesc* d_tus, uint32_t num_tus, TokenStreamSoA& ts,
                             bool no_markers, bool macros, std::vector<std::string>& out)
{
    double ms = 0;
    run_gpu_preprocessor(vfs, d_tus, num_tus, ts, ms);
    GpuPpCache& C = g_pp_cache;
    ReportReader rd{vfs};
    out.assign(num_tus, "");
    if (macros) {
        std::vector<PpTuState> st(num_tus);
        HIP_CHECK(hipMemcpy(st.data(), C.states.ptr, sizeof(PpTuState) * num_tus, hipMemcpyDeviceToHost));
        std::vector<VfsMacroDef>   defs(C.num_vmd_defs);
        std::vector<VfsMacroParam> params(C.vmd_params.cap / sizeof(VfsMacroParam));
        std::vector<char>          text(C.vmd_text.cap);
        HIP_CHECK(hipMemcpy(defs.data(), C.vmd_defs.ptr, sizeof(VfsMacroDef) * defs.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(params.data(), C.vmd_params.ptr, sizeof(VfsMacroParam) * params.size(), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(text.data(), C.vmd_text.ptr, text.size(), hipMemcpyDeviceToHost));
        for (uint32_t t = 0; t < num_tus; t++) {
            std::vector<PpMacroVer> mv(st[t].num_macros);
            if (!mv.empty()) HIP_CHECK(hipMemcpy(mv.data(), st[t].macros, sizeof(PpMacroVer) * mv.size(), hipMemcpyDeviceToHost));
            for (const PpMacroVer& m : mv) {
                if (m.undef_epoch != UINT32_MAX) continue;
                const VfsMacroDef& d = defs[m.def_id];
                const std::string name(&text[d.name_off], d.name_len), body(&text[d.body_off], d.body_len);
                if (d.num_params < 0 && body == name) continue; // computed, like __LINE__
                std::string& o = out[t];
                o += "#define " + name;
                if (d.num_params >= 0) {
                    o += "(";
                    for (int k = 0; k < d.num_params + d.has_named_va; k++) {
                        const VfsMacroParam& p = params[d.param_start + (uint32_t)k];
                        o += (k ? "," : "") + std::string(&text[p.off], p.len);
                    }
                    if (d.is_variadic) o += d.has_named_va || d.num_params == 0 ? "..." : ",...";
                    o += ")";
                }
                o += " " + body + "\n";
            }
        }
        return;
    }
    const uint32_t n = C.report.total_chunks;
    std::vector<PpChunk>  chunks(n);
    std::vector<uint32_t> off(n + 1);
    if (n) HIP_CHECK(hipMemcpy(chunks.data(), C.flat_chunks.ptr, sizeof(PpChunk) * n, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(off.data(), C.cout_off.ptr, sizeof(uint32_t) * (n + 1), hipMemcpyDeviceToHost));
    const std::string text = rd.bytes(ts.d_src, ts.src_size);
    std::unordered_map<int32_t, std::string> names;
    auto name_of = [&](int32_t id) -> const std::string& {
        auto it = names.find(id);
        return it != names.end() ? it->second : names.emplace(id, rd.file(id)).first->second;
    };
    std::vector<int32_t>  cur_file(num_tus, INT32_MIN);
    std::vector<uint32_t> cur_line(num_tus, 1u);
    // In assembly, line ends and spaces mean something. A chunk can begin inside a line, and what a macro
    // expands to is set off with PP_SEP, which only has to become a space between two words there.
    const bool as = C.assembler;
    std::vector<uint16_t> before(as ? n : 0u);
    if (!before.empty()) {
        uint16_t* d_before = C.text_before.ensure<uint16_t>(n);
        k_bytes_before<<<std::min(1024u, (n + 127u) / 128u), 128>>>(vfs.d_data, vfs.data_size, (const PpChunk*)C.flat_chunks.ptr, n, d_before);
        HIP_CHECK(hipMemcpy(before.data(), d_before, sizeof(uint16_t) * n, hipMemcpyDeviceToHost));
    }
    std::vector<size_t> sizes(num_tus, 0u);
    for (uint32_t c = 0; c < n; c++) sizes[chunks[c].tu_id] += off[c + 1] - off[c];
    for (uint32_t t = 0; t < num_tus; t++) out[t].reserve(sizes[t] + sizes[t] / 64u + 256u);
    std::vector<uint8_t> own_end(num_tus, 0), sep(num_tus, 0); // the last line end was added to its chunk; a PP_SEP is due
    auto word = [](char c) { return is_ident_cont_ch((unsigned char)c) || c == '.'; };
    for (uint32_t c = 0; c < n; c++) {
        const PpChunk& k = chunks[c];
        std::string& o = out[k.tu_id];
        if ((k.flags & CHK_TU_END) || off[c + 1] == off[c]) continue;
        uint32_t& line = cur_line[k.tu_id];
        const bool same = cur_file[k.tu_id] == k.file_id && !(k.flags & CHK_TMPL_BLOB);
        const char last = as ? (char)(before[c] & 0xFFu) : '\0';
        const bool inside = !(k.flags & CHK_TMPL_BLOB) && last != '\0' && (last != '\n' || before[c] >> 8 == '\\');
        if (inside && own_end[k.tu_id] && !o.empty()) o.back() = ' ';
        if (!no_markers && !inside) {
            if (same && k.line_start >= line && k.line_start - line <= 8u) o.append(k.line_start - line, '\n');
            else o += "# " + std::to_string(k.line_start) + " \"" + name_of(k.file_id) + "\"\n";
        }
        cur_file[k.tu_id] = k.file_id;
        // The last line end of a chunk was added to it, unless it is needed to finish a line.
        uint32_t end = off[c + 1];
        const bool twice = end - off[c] >= 2u && text[end - 1] == '\n' && text[end - 2] == '\n';
        if (twice) end--;
        own_end[k.tu_id] = !twice && text[end - 1] == '\n';
        line = k.line_start + (uint32_t)std::count(text.begin() + off[c], text.begin() + end, '\n');
        if (no_markers) {
            for (uint32_t i = off[c]; i < end; i++) {
                const char ch = text[i];
                if (ch == '\n' && (o.empty() || o.back() == '\n')) continue; // -P leaves empty lines out
                if (as && (ch == PP_PAINT || ch == PP_SEP)) { sep[k.tu_id] = 1; continue; }
                if (sep[k.tu_id] && !o.empty() && word(o.back()) && word(ch)) o += ' ';
                sep[k.tu_id] = 0;
                o += ch == PP_PAINT || ch == PP_SEP ? ' ' : as && ch == ASM_DOLLAR ? '$' : ch;
            }
            continue;
        }
        for (uint32_t i = off[c]; i < end;) { // whole stretches between the marks
            const uint32_t e = next_text_mark(text.data(), i, end);
            if (sep[k.tu_id] && !o.empty() && word(o.back()) && word(e > i ? text[i] : text[e] == ASM_DOLLAR ? ASM_DOLLAR : '\0')) o += ' ';
            if (e > i) sep[k.tu_id] = 0;
            o.append(text, i, e - i);
            if (e == end) break;
            if (text[e] == ASM_DOLLAR) { o += as ? '$' : ASM_DOLLAR; sep[k.tu_id] = 0; }
            else if (as) sep[k.tu_id] = 1;
            else o += ' ';
            i = e + 1u;
        }
    }
}
