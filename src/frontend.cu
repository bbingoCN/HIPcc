#include "frontend_api.hpp"
#include "gpu_preprocess.cuh"
#include "gpu_lexer.cuh"
#include "gpu_struct_index.cuh"
#include <unordered_map>

void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id)
{
    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    if (tr) { fprintf(stderr, "[TRACE] PP start (tus=%u)\n", num_tus); fflush(stderr); }
    run_gpu_preprocessor(vfs, d_tus, num_tus, ts, prof.gpu_preprocess_ms, false, d_tu_pch_id);
    prof.total_pp_bytes = ts.src_size;
    if (const char* path = getenv("GPUCC_DUMP_PP")) { // the preprocessed text of the whole batch, for debugging
        std::vector<char> text(ts.src_size);
        CUDA_CHECK(cudaMemcpy(text.data(), ts.d_src, ts.src_size, cudaMemcpyDeviceToHost));
        for (char& c : text) if (c == PP_PAINT || c == PP_SEP || c == '\0') c = ' ';
        if (FILE* f = fopen(path, "w")) { fwrite(text.data(), 1, text.size(), f); fclose(f); }
    }
    if (tr) { fprintf(stderr, "[TRACE] PP done (%.2fms, pp_bytes=%u)\n", prof.gpu_preprocess_ms, ts.src_size); fflush(stderr); }
    run_gpu_data_parallel_lexer(ts, d_tus, num_tus, prof.gpu_lex_dfa_ms, prof.gpu_lex_tok_ms, g_pp_cache.unsigned_char, g_pp_cache.report.lex_err);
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
    run_gpu_data_parallel_lexer(pch_ts, d_pch_tus, num_pchs, m_dfa, m_tok, g_pp_cache.unsigned_char, g_pp_cache.report.lex_err);
    // Each file that uses a shared header with an error or a #warning in it has to show that itself.
    const GpuPpCache::Report& R = g_pp_cache.report;
    uint32_t bad = 0;
    for (const PpNote& n : R.notes) if (n.code != PPN_HAS_INCLUDE) bad |= 1u << n.tu;
    for (uint32_t t = 0; t < R.exp_err.size(); t++) if (R.exp_err[t] != ~0ULL) bad |= 1u << t;
    if (!R.lex_err.empty()) bad = ~0u;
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
    CUDA_CHECK(cudaMalloc(&d_ptus, sizeof(TuDesc) * K));
    CUDA_CHECK(cudaMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, cudaMemcpyHostToDevice));
    run_gpu_pp_refresh_pch_states(vfs, d_ptus, K, out_ms);
    cudaFree(d_ptus);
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

void gpu_frontend_set_options(const FrontendOptions& o) { g_pp_cache.unsigned_char = o.unsigned_char; }

namespace {
// Text and tables of the last run, read back for a message.
struct ReportReader {
    const GpuVfs& vfs;
    GpuPpCache&   C = g_pp_cache;
    std::vector<uint32_t> cout_off;
    std::vector<uint32_t> tu_off;

    std::string bytes(const char* d, size_t n) const {
        std::string s(n, '\0');
        if (n) CUDA_CHECK(cudaMemcpy(&s[0], d, n, cudaMemcpyDeviceToHost));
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
        CUDA_CHECK(cudaMemcpy(&e, vfs.d_files + id, sizeof(e), cudaMemcpyDeviceToHost));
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
        CUDA_CHECK(cudaMemcpy(&c, (const PpChunk*)C.flat_chunks.ptr + cid, sizeof(c), cudaMemcpyDeviceToHost));
        return c;
    }
    std::string macro(uint32_t def) const {
        if (def >= C.num_vmd_defs) return "?";
        VfsMacroDef d;
        CUDA_CHECK(cudaMemcpy(&d, (const VfsMacroDef*)C.vmd_defs.ptr + def, sizeof(d), cudaMemcpyDeviceToHost));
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
            CUDA_CHECK(cudaMemcpy(&e, vfs.d_files + n.file_id, sizeof(e), cudaMemcpyDeviceToHost));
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
            CUDA_CHECK(cudaMemcpy(cout_off.data(), C.cout_off.ptr, sizeof(uint32_t) * (n + 1), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(tu_off.data(), C.tu_coff_final.ptr, sizeof(uint32_t) * tu_off.size(), cudaMemcpyDeviceToHost));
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
        CUDA_CHECK(cudaMemcpy(&e, vfs.d_files + n.file_id, sizeof(e), cudaMemcpyDeviceToHost));
        out.missing.push_back({n.tu, rd.bytes(vfs.d_paths + e.path_off, e.path_len), e.include_dir_id,
                               std::string(n.name, n.name_len), n.quoted != 0, n.next != 0, n.code == PPE_INCLUDE});
    }
    for (uint32_t t = 0; t < R.exp_err.size(); t++) {
        const unsigned long long k = R.exp_err[t];
        if (k == ~0ULL) continue;
        const uint32_t cid = (uint32_t)(k >> 32);
        const int32_t code = (int32_t)((k >> 26) & 63u);
        uint64_t def = 0;
        CUDA_CHECK(cudaMemcpy(&def, (const uint64_t*)C.stage_off.ptr + cid, sizeof(def), cudaMemcpyDeviceToHost));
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
    CUDA_CHECK(cudaMemcpy(seen.data(), C.all_seen.ptr, seen.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    std::vector<PpTuState> st(num_tus);
    CUDA_CHECK(cudaMemcpy(st.data(), C.states.ptr, sizeof(PpTuState) * num_tus, cudaMemcpyDeviceToHost));
    std::vector<std::vector<int32_t>> out(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        out[t].push_back(st[t].base_fid);
        for (uint32_t f = 0; f < words * 32u; f++)
            if (((seen[(size_t)t * words + f / 32u] >> (f % 32u)) & 1u) && (int32_t)f != st[t].base_fid) out[t].push_back((int32_t)f);
    }
    return out;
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
        CUDA_CHECK(cudaMemcpy(st.data(), C.states.ptr, sizeof(PpTuState) * num_tus, cudaMemcpyDeviceToHost));
        std::vector<VfsMacroDef>   defs(C.num_vmd_defs);
        std::vector<VfsMacroParam> params(C.vmd_params.cap / sizeof(VfsMacroParam));
        std::vector<char>          text(C.vmd_text.cap);
        CUDA_CHECK(cudaMemcpy(defs.data(), C.vmd_defs.ptr, sizeof(VfsMacroDef) * defs.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(params.data(), C.vmd_params.ptr, sizeof(VfsMacroParam) * params.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(text.data(), C.vmd_text.ptr, text.size(), cudaMemcpyDeviceToHost));
        for (uint32_t t = 0; t < num_tus; t++) {
            std::vector<PpMacroVer> mv(st[t].num_macros);
            if (!mv.empty()) CUDA_CHECK(cudaMemcpy(mv.data(), st[t].macros, sizeof(PpMacroVer) * mv.size(), cudaMemcpyDeviceToHost));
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
    if (n) CUDA_CHECK(cudaMemcpy(chunks.data(), C.flat_chunks.ptr, sizeof(PpChunk) * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(off.data(), C.cout_off.ptr, sizeof(uint32_t) * (n + 1), cudaMemcpyDeviceToHost));
    const std::string text = rd.bytes(ts.d_src, ts.src_size);
    std::unordered_map<int32_t, std::string> names;
    auto name_of = [&](int32_t id) -> const std::string& {
        auto it = names.find(id);
        return it != names.end() ? it->second : names.emplace(id, rd.file(id)).first->second;
    };
    std::vector<int32_t>  cur_file(num_tus, INT32_MIN);
    std::vector<uint32_t> cur_line(num_tus, 1u);
    for (uint32_t c = 0; c < n; c++) {
        const PpChunk& k = chunks[c];
        std::string& o = out[k.tu_id];
        if ((k.flags & CHK_TU_END) || off[c + 1] == off[c]) continue;
        uint32_t& line = cur_line[k.tu_id];
        const bool same = cur_file[k.tu_id] == k.file_id && !(k.flags & CHK_TMPL_BLOB);
        if (!no_markers) {
            if (same && k.line_start >= line && k.line_start - line <= 8u) o.append(k.line_start - line, '\n');
            else o += "# " + std::to_string(k.line_start) + " \"" + name_of(k.file_id) + "\"\n";
        }
        cur_file[k.tu_id] = k.file_id;
        // The last line end of a chunk was added to it, unless it is needed to finish a line.
        uint32_t end = off[c + 1];
        if (end - off[c] >= 2u && text[end - 1] == '\n' && text[end - 2] == '\n') end--;
        line = k.line_start;
        for (uint32_t i = off[c]; i < end; i++) {
            const char ch = text[i];
            if (ch == '\n') line++;
            if (no_markers && ch == '\n' && (o.empty() || o.back() == '\n')) continue; // -P leaves empty lines out
            o += (ch == PP_PAINT || ch == PP_SEP) ? ' ' : ch;
        }
    }
}
