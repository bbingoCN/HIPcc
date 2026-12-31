#pragma once
#include "host_x86_insn.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <map>
#include <memory>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

// ============================================================
// Assembler for x86-64 in GNU as syntax (AT&T operands), from text to a relocatable ELF64 object.
//
// Text goes in through source(), any number of times; code that is already encoded goes in through
// byte() and add_fix(). Both write to the current section, so compiled code and inline asm share
// labels, sections and macros the way they do in one assembly file. finish() lays everything out.
//
// Whatever isn't supported is an error that names it. Nothing is skipped or guessed.
// ============================================================
namespace x86as {

// With this set, a symbol with a name that starts with STRING_MARK stands on every .ascii string, for -S.
inline bool mark_strings = false;
constexpr char STRING_MARK = '\1';

inline const char* reloc_name(uint32_t t) {
    static const std::map<uint32_t, const char*> names = {
        {1, "R_X86_64_64"}, {2, "R_X86_64_PC32"}, {4, "R_X86_64_PLT32"}, {9, "R_X86_64_GOTPCREL"},
        {10, "R_X86_64_32"}, {11, "R_X86_64_32S"}, {12, "R_X86_64_16"}, {13, "R_X86_64_PC16"}, {14, "R_X86_64_8"},
        {15, "R_X86_64_PC8"}, {24, "R_X86_64_PC64"}, {23, "R_X86_64_TPOFF32"}, {22, "R_X86_64_GOTTPOFF"},
        {19, "R_X86_64_TLSGD"}, {20, "R_X86_64_TLSLD"}, {21, "R_X86_64_DTPOFF32"}, {41, "R_X86_64_GOTPCRELX"},
        {42, "R_X86_64_REX_GOTPCRELX"}, {26, "R_X86_64_GOTPC32"}, {25, "R_X86_64_GOTOFF64"}, {32, "R_X86_64_SIZE32"}, {33, "R_X86_64_SIZE64"}};
    auto it = names.find(t);
    return it == names.end() ? nullptr : it->second;
}


enum : uint32_t { SHF_W = 1, SHF_A = 2, SHF_X = 4, SHF_M = 0x10, SHF_S = 0x20, SHF_INFO = 0x40, SHF_LINK_ORDER = 0x80, SHF_G = 0x200, SHF_T = 0x400, SHF_RETAIN = 0x200000, SHF_E = 0x80000000u };
enum : uint32_t { SHT_PROGBITS = 1, SHT_SYMTAB = 2, SHT_STRTAB = 3, SHT_RELA = 4, SHT_NOTE = 7, SHT_NOBITS = 8, SHT_INIT_ARRAY = 14, SHT_FINI_ARRAY = 15, SHT_PREINIT_ARRAY = 16, SHT_GROUP = 17, SHT_X86_64_UNWIND = 0x70000001 };
enum : uint8_t { STB_LOCAL = 0, STB_GLOBAL = 1, STB_WEAK = 2, STB_GNU_UNIQUE = 10, STT_NOTYPE = 0, STT_OBJECT = 1, STT_FUNC = 2, STT_SECTION = 3, STT_FILE = 4, STT_COMMON = 5, STT_TLS = 6, STT_GNU_IFUNC = 10 };
enum RelType : uint32_t {
    REL_64 = 1, REL_PC32 = 2, REL_GOT32 = 3, REL_PLT32 = 4, REL_GOTPCREL = 9, REL_32 = 10, REL_32S = 11, REL_16 = 12, REL_PC16 = 13, REL_8 = 14, REL_PC8 = 15, REL_DTPOFF64 = 17, REL_TPOFF64 = 18, REL_TLSGD = 19, REL_TLSLD = 20,
    REL_DTPOFF32 = 21, REL_GOTTPOFF = 22, REL_TPOFF32 = 23, REL_PC64 = 24, REL_GOTOFF64 = 25, REL_GOTPC32 = 26, REL_GOT64 = 27, REL_GOTPCREL64 = 28, REL_GOTPC64 = 29, REL_GOTPLT64 = 30, REL_PLTOFF64 = 31, REL_SIZE32 = 32, REL_SIZE64 = 33,
    REL_GOTPC32_TLSDESC = 34, REL_TLSDESC_CALL = 35, REL_GOTPCRELX = 41, REL_REX_GOTPCRELX = 42
};

class Assembler {
public:
    std::string error;                    // the first one, with the place
    std::vector<std::string> warnings;
    std::vector<std::string> include_dirs;
    bool elf32 = false;                   // as --32: a 32-bit object. Call start32() first.
    void start32() { elf32 = true; mode = 32; }
    std::string where;                    // for messages about text that has no file: "inline asm of function f"

    Assembler() {
        set_section(".text", SHF_A | SHF_X, SHT_PROGBITS);
    }

    // ---- code that is already encoded ----
    int  symbol(std::string_view name) { // index of the symbol, which exists from now on
        auto it = names.find(name);
        if (it != names.end()) return it->second;
        const int i = new_symbol(std::string(name));
        names.emplace(std::string_view(symbols[i].name), i);
        return i;
    }
    int  new_label() { return new_symbol(std::string()); } // without a name, to be placed with place()
    void place(int sym) { Symbol& s = symbols[sym]; s.def = Symbol::Label; s.seg = seg; s.frag = (uint32_t)cur().frags.size() - 1; s.off = pos(); }
    void byte(uint8_t b) { cur().data.push_back(b); }
    void bytes(const uint8_t* p, size_t n) { cur().data.insert(cur().data.end(), p, p + n); }
    uint32_t pos() { return (uint32_t)cur().data.size(); } // only differences between two of these mean something
    void code_follows() { cur().after_data = false; }
    // The `f.size` bytes at `at` are to become f.val; `end` is the position a relative value counts from.
    void add_fix(const Fix& f, uint32_t at, uint32_t end, bool branch = false) {
        Seg& s = cur();
        const size_t text = fix_text.size();
        fix_text.append(cur_text, 0, 120);
        if (!where.empty()) fix_text.append("' of `").append(where);
        s.fixes.push_back({f, (uint32_t)s.frags.size() - 1, at, (int32_t)(end - at), branch, mode, line, (uint32_t)text, (uint32_t)(fix_text.size() - text)});
    }
    void set_global(int sym, bool weak) { symbols[sym].bind = weak ? STB_WEAK : STB_GLOBAL; symbols[sym].explicit_bind = true; }
    void set_type(int sym, uint8_t type) { symbols[sym].type = type; }
    void set_size_here(int sym) { Val v; v.sym = here(); v.sub = sym; symbols[sym].size = v; symbols[sym].has_size = true; }
    bool set_alias(int sym, int target) { Val v; v.sym = target; return assign(sym, v, false); }
    void set_section(std::string_view name, uint32_t flags, uint32_t type) {
        const int i = find_section(name, flags, type, 0, {}, -1);
        enter(i, 0);
    }
    void align(uint64_t to) { add_align(to, -1, 1, 0, false); }
    bool define_here(int sym) { return define_label(sym); }
    int  current_section() const { return seg; }
    int  current_mode() const { return mode; }

    // ---- for asm that is only a part of a file ----
    bool part_of_file = false; // `.set alias, function` may mean a symbol that another object of the file defines
    bool uses_groups() const { return std::any_of(sections.begin(), sections.end(), [](const Section& s) { return !s.group.empty() || s.unique >= 0 || s.link >= 0; }); }
    // What the text says about symbols it doesn't define: attribute(name, global, weak, visibility),
    // alias(name, target, offset, global, weak) and version(name, name@VERSION). To be called after finish().
    template <class A, class B, class C> void outside_symbols(A attribute, B alias, C version) {
        for (size_t i = 0; i < symbols.size(); i++) {
            const Symbol& s = symbols[i];
            if (s.name.empty() || s.reg) continue;
            const bool global = s.bind != STB_LOCAL, weak = s.bind == STB_WEAK;
            if (s.def == Symbol::Undefined) { if (s.explicit_bind || s.vis) attribute(s.name, global, weak, s.vis); continue; }
            if (s.def != Symbol::Equ) continue;
            Val v;
            v.sym = (int)i;
            const Result r = resolve(v);
            if (r.ok && !r.sub && r.kind == Result::Ext) alias(s.name, symbols[r.sym].name, r.c, global, weak);
        }
        for (const auto& v : symvers) if (symbols[v.first].def == Symbol::Undefined) version(symbols[v.first].name, symbols[v.first].version);
    }

    // ---- text ----
    bool source(std::string_view text, std::string_view file = {}) {
        if (!error.empty()) return false;
        std::string clean;
        if (!strip_comments(text, clean)) return false;
        push_input(std::move(clean), std::string(file), 1);
        const size_t depth = inputs.size() - 1, conds = cond.size();
        std::string st;
        ended = false;
        while (error.empty() && !ended) {
            number_lines();
            if (!next_statement(st, depth)) break;
            statement(st);
        }
        while (inputs.size() > depth) pop_input();
        if (error.empty() && cond.size() > conds) fail("`.if' without `.endif'");
        cond.resize(conds);
        line = 0;
        return error.empty();
    }

    bool finish(std::vector<uint8_t>& obj) {
        if (error.empty()) finish_cfi();
        if (error.empty()) for (auto& n : fwd_labels) if (n.second >= 0) { fail_at("", "label `" + std::to_string(n.first) + "' is used with `f' but never defined after that"); break; }
        if (error.empty()) layout();
        if (error.empty()) relocate();
        if (error.empty()) write_elf(obj);
        return error.empty();
    }

private:
    // An expression that isn't a plain sum: `a op b`
    enum Op : uint8_t { O_NONE, O_MUL, O_DIV, O_MOD, O_SHL, O_SHR, O_OR, O_ORNOT, O_XOR, O_AND, O_ADD, O_SUB, O_EQ, O_NE, O_LT, O_LE, O_GT, O_GE, O_ANDAND, O_OROR, O_NEG, O_NOT, O_LNOT };

    struct Symbol {
        std::string name;
        enum Def : uint8_t { Undefined, Label, Equ, Common } def = Undefined;
        uint8_t  bind = STB_LOCAL, type = STT_NOTYPE, vis = 0;
        bool     explicit_bind = false, local = false, has_size = false, used = false, needed = false; // needed: a relocation names it
        bool     section_name = false;         // the name of a section, which is a symbol of its own kind in the object
        bool     unsized_ref = false;          // was used before it was defined
        bool     reg = false;                  // stands for a register: `.set ptr, %rdi`, or for %rdi itself in `.if %rdi == %rdi`
        int32_t  seg = -1;                     // Label
        uint32_t frag = 0, off = 0;
        Op       op = O_NONE;                  // Equ: a, or `a op b`
        Val      a, b, size;
        int32_t  current = -1;                 // Equ with a name: the nameless copy that holds the present value
        int32_t  alias_of = -1;                // the copy's way back
        uint64_t align = 0;                    // Common
        std::string reg_name, version;
        uint32_t elf = 0;
    };

    // Fixed bytes, then a part whose size depends on the layout
    struct Frag {
        enum Kind : uint8_t { None, Jump, Align, Space, Org, Leb, Advance } kind = None;
        uint32_t start = 0, len = 0;           // of the fixed bytes in Seg::data
        uint32_t addr = 0, var = 0;            // address of the fixed bytes; size of the other part
        uint32_t region = 0;                   // alignments before it in the section
        Val      val;                          // target, count or value
        uint8_t  op = 0, mode = 64, unit = 1;  // jump opcode; mode; bytes per fill value
        bool     nops = false, lead = false, is_long = false, sign = false;
        int64_t  fill = 0;
        uint64_t to = 0, max = 0;              // alignment
        int      line = 0;
        std::string text;                      // for messages
    };
    struct Fixup {
        Fix      f;
        uint32_t frag, at;                     // position in Seg::data
        int32_t  end;                          // distance to where a relative value counts from
        bool     branch;
        int      mode, line;
        uint32_t text, text_len;               // for messages, in fix_text
    };
    struct Seg { // one subsection
        int      section = 0, number = 0;
        std::vector<uint8_t> data;
        std::vector<Frag>    frags{1};
        std::vector<Fixup>   fixes;
        uint32_t base = 0;                     // address in the section
        bool     after_data = false;           // the last thing written was data, not an instruction
    };
    struct Reloc { uint64_t off; int sym; int section; uint32_t type; int64_t add; };
    struct Section {
        std::string name;
        uint32_t type = SHT_PROGBITS;
        uint64_t flags = 0, align = 1, entsize = 0;
        std::string group;
        bool     comdat = false;
        int      link = -1, unique = -1;       // `o` flag: symbol whose section this one describes
        std::vector<int> segs;
        std::vector<uint8_t> out;
        std::vector<Reloc>   relocs;
        uint64_t size = 0;
        uint32_t shndx = 0;
    };

    struct Input {
        std::string text;
        size_t      pos = 0;
        std::string file;
        int         line = 0;
        size_t      conds = 0;                 // open .if when this began, for .exitm
        bool        macro = false;
    };
    struct Param { std::string name, dflt; bool req = false, vararg = false; };
    struct Macro { std::vector<Param> params; std::string body; int count = 0; };
    struct Cond { bool on, done, outer, was_else; };

    std::deque<Symbol>  symbols;
    std::unordered_map<std::string_view, int> names;
    std::deque<Seg>     segs;
    std::deque<Section> sections;
    std::unordered_map<std::string, int> section_ids;
    int                 seg = -1, prev_seg = -1;
    std::vector<std::pair<int, int>> stack;    // .pushsection
    std::deque<Input>   inputs;
    std::vector<Cond>   cond;
    std::unordered_map<std::string, Macro> macros;
    std::unordered_map<int, int> last_label;   // `1b`
    std::map<int, int>  fwd_labels;            // `1f`, or -1
    int                 mode = 64, line = 0, macro_calls = 0;
    bool                altmacro = false, ended = false;
    int                 local_seq = 0;
    std::string         cur_text;              // the statement, for messages
    std::string         fix_text;              // the statements of all fixups, one after the other
    std::vector<std::string> files;            // .file "name"
    uint8_t             pending_prefix = 0;

    Seg& cur() { return segs[seg]; }

    // ---- messages ----
    std::string place_text() const {
        std::string s = cur_text.substr(0, 120);
        return s;
    }
    std::string current_file() const {
        for (size_t i = inputs.size(); i-- > 0;) if (!inputs[i].file.empty()) return inputs[i].file;
        return {};
    }
    std::string location(int ln) const {
        const std::string f = current_file();
        if (!f.empty()) return f + ":" + std::to_string(ln) + ": ";
        return where.empty() ? std::string() : where + ": ";
    }
    bool fail(const std::string& m) { return fail_at(cur_text, m); }
    bool fail_at(std::string_view text, const std::string& m, int ln = -1) {
        if (error.empty()) {
            error = location(ln < 0 ? line : ln) + (part_of_file ? "" : "error: ") + m;
            if (!text.empty() && m.find(text) == std::string::npos) {
                std::string t(text.substr(0, 120));
                for (char& c : t) if (c == '\t' || c == '\n') c = ' ';
                error += " in `" + t + "'";
            }
        }
        return false;
    }
    void warn(const std::string& m) { if (warnings.size() < 100) warnings.push_back(location(line) + (part_of_file ? "" : "warning: ") + m); }

    // ---- characters ----
    static bool space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\f'; }
    static bool name_start(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '.' || c == '$' || (c & 0x80); }
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    static bool name_char(char c) { return name_start(c) || digit(c); }
    static std::string_view trim(std::string_view s) {
        while (!s.empty() && space(s.front())) s.remove_prefix(1);
        while (!s.empty() && space(s.back())) s.remove_suffix(1);
        return s;
    }
    static std::string lower(std::string_view s) { std::string r(s); for (char& c : r) if (c >= 'A' && c <= 'Z') c += 32; return r; }
    // End of the string literal that starts at p
    static size_t skip_string(std::string_view s, size_t p) {
        for (p++; p < s.size() && s[p] != '"'; p++) if (s[p] == '\\') p++;
        return p < s.size() ? p + 1 : s.size();
    }

    // End of the character constant that starts at p: 'a 'a' '\n '\n'
    static size_t skip_char(std::string_view s, size_t p) {
        p += p + 1 < s.size() && s[p + 1] == '\\' ? 3 : 2;
        return std::min(s.size(), p < s.size() && s[p] == '\'' ? p + 1 : p);
    }

    // Comments become spaces.
    // `# 12 "file"` lines stay, because they say where the next line comes from.
    bool strip_comments(std::string_view s, std::string& out) {
        out.reserve(s.size() + 1);
        bool bol = true;
        [[maybe_unused]] size_t seen = 0; // up to here, blocks are of no use
        for (size_t i = 0; i < s.size();) {
#if defined(__AVX2__)
            // Whole blocks as long as nothing in them could begin a comment or a string
            const size_t from = i;
            for (; i >= seen && i + 32 <= s.size(); i += 32) {
                const __m256i v = _mm256_loadu_si256((const __m256i*)(s.data() + i));
                auto is = [&](char c) { return _mm256_cmpeq_epi8(v, _mm256_set1_epi8(c)); };
                const uint32_t stop = (uint32_t)_mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(is('/'), is('#')), _mm256_or_si256(is('"'), is('\''))));
                if (stop) { seen = i + (size_t)__builtin_ctz(stop) + 1; break; }
                const __m256i white = _mm256_or_si256(is('\t'), _mm256_or_si256(is('\r'), is('\f')));
                char block[32];
                _mm256_storeu_si256((__m256i*)block, _mm256_blendv_epi8(v, _mm256_set1_epi8(' '), white));
                out.append(block, 32);
            }
            if (i > from) {
                size_t k = i;
                while (k > from && space(s[k - 1])) k--;
                if (k > from) bol = s[k - 1] == '\n';
                if (i == s.size()) break;
            }
#endif
            const char c = s[i];
            if (c == '\n') { out += c; i++; bol = true; continue; }
            if (space(c)) { out += ' '; i++; continue; }
            if (c == '/' && i + 1 < s.size() && s[i + 1] == '*') {
                const size_t e = s.find("*/", i + 2);
                if (e == std::string_view::npos) return fail_at("", "comment without an end");
                out += ' ';
                for (size_t k = i; k < e; k++) if (s[k] == '\n') out += '\n';
                i = e + 2;
                continue;
            }
            if (c == '#') {
                const size_t e = std::min(s.find('\n', i), s.size());
                size_t k = i + 1;
                while (k < e && space(s[k])) k++;
                if (bol && k < e && digit(s[k])) {
                    size_t q = k;
                    while (q < e && digit(s[q])) q++;
                    while (q < e && space(s[q])) q++;
                    if (q == e || s[q] == '"') out.append(s.substr(i, e - i));
                }
                i = e;
                continue;
            }
            bol = false;
            if (c == '"') { const size_t e = skip_string(s, i); out.append(s.substr(i, e - i)); i = e; continue; }
            if (c == '\'' && i + 1 < s.size() && s[i + 1] != '\n') { // becomes its number, so that nothing further on mistakes it for syntax
                const size_t e = skip_char(s, i);
                static const char ESC[] = "bfnrt", TO[] = "\b\f\n\r\t";
                const char* x = s[i + 1] == '\\' && i + 2 < s.size() ? strchr(ESC, s[i + 2]) : nullptr;
                const char v = s[i + 1] != '\\' ? s[i + 1] : x && *x ? TO[x - ESC] : i + 2 < s.size() ? s[i + 2] : 0;
                if (s[i + 1] == '\\' && digit(v)) return fail_at("", "octal character constants are not supported");
                out += std::to_string((int)(unsigned char)v);
                i = e;
                continue;
            }
            out += c;
            i++;
        }
        if (!out.empty() && out.back() != '\n') out += '\n';
        return true;
    }

    void push_input(std::string text, std::string file, int ln, bool macro = false) {
        inputs.emplace_back();
        Input& i = inputs.back();
        i.text = std::move(text);
        i.file = std::move(file);
        i.line = ln;
        i.conds = cond.size();
        i.macro = macro;
    }
    void pop_input() { inputs.pop_back(); }

    static size_t statement_end(std::string_view t, size_t p) {
        while (p < t.size() && t[p] != '\n' && t[p] != ';') {
            if (t[p] == '"') p = skip_string(t, p);
            else if (t[p] == '\'' && p + 1 < t.size() && t[p + 1] != '\n') p = skip_char(t, p);
            else p++;
        }
        return std::min(p, t.size());
    }
    bool next_statement(std::string& st, size_t depth) {
        while (inputs.size() > depth) {
            Input& in = inputs.back();
            if (in.pos >= in.text.size()) {
                if (inputs.size() == depth + 1) return false;
                pop_input();
                continue;
            }
            const size_t e = statement_end(in.text, in.pos);
            if (!in.macro) line = in.line;
            st.assign(in.text, in.pos, e - in.pos);
            if (e < in.text.size() && in.text[e] == '\n') in.line++;
            in.pos = e + 1;
            size_t k = 0;
            while (k < st.size() && space(st[k])) k++;
            if (k == st.size()) continue;
            if (st[k] == '#') { // # 12 "file"
                char* q;
                in.line = (int)strtol(st.c_str() + k + 1, &q, 10);
                const char* f = strchr(q, '"');
                if (f) { const char* fe = strchr(f + 1, '"'); if (fe) in.file.assign(f + 1, fe); }
                continue;
            }
            return true;
        }
        return false;
    }

    // Large tables are little else than lines like `.byte 0x09, 0x54`. This writes the ones that come next, as long as
    // they have nothing but numbers, and leaves the first other statement to statement().
    void number_lines() {
        if (!active()) return;
        Input& in = inputs.back();
        const char* const t = in.text.data();
        const size_t n = in.text.size();
        for (;;) {
            size_t p = in.pos;
            int lines = 0;
            for (; p < n && (space(t[p]) || t[p] == '\n'); p++) lines += t[p] == '\n';
            size_t e = p;
            while (e < n && (t[e] == '.' || digit(t[e]) || (t[e] >= 'a' && t[e] <= 'z'))) e++;
            const std::string_view d(t + p, e - p);
            if (d.size() < 4 || d[0] != '.' || e == n || !space(t[e])) return;
            const int size = d == ".byte" ? 1 : d == ".long" || d == ".int" || d == ".4byte" ? 4 : d == ".short" || d == ".word" || d == ".2byte" || d == ".value" ? 2 : d == ".quad" || d == ".8byte" ? 8 : 0;
            if (!size || (!macros.empty() && macros.count(std::string(d)))) return;
            uint8_t buf[256];
            size_t  used = 0;
            std::vector<uint8_t>& data = cur().data;
            const size_t before = data.size();
            for (p = e;;) {
                while (p < n && space(t[p])) p++;
                const bool minus = p < n && t[p] == '-';
                p += minus;
                uint64_t v = 0;
                const size_t st = p;
                size_t digits = 0;
                bool plain = true;
                if (p + 1 < n && t[p] == '0' && t[p + 1] == 'x') {
                    for (p += 2; p < n; p++, digits++) {
                        const char c = t[p], l = (char)(c | 32);
                        if (!digit(c) && (l < 'a' || l > 'f')) break;
                        v = v << 4 | (uint64_t)(digit(c) ? c - '0' : l - 'a' + 10);
                    }
                    plain = digits && digits <= 16;
                } else {
                    for (; p < n && digit(t[p]); p++, digits++) v = v * 10 + (uint64_t)(t[p] - '0');
                    plain = digits && digits <= 18 && (digits == 1 || t[st] != '0'); // not an octal one
                }
                while (p < n && space(t[p])) p++;
                const bool more = p < n && t[p] == ',', end = p == n || t[p] == '\n' || t[p] == ';';
                if (!plain || (!more && !end) || (size < 8 && v >> (8 * size))) { data.resize(before); return; }
                if (minus) v = 0 - v;
                memcpy(buf + used, &v, 8);
                used += (size_t)size;
                if (used > sizeof buf - 8 || end) { data.insert(data.end(), buf, buf + used); used = 0; }
                if (end) break;
                p++;
            }
            in.line += lines + (p < n && t[p] == '\n');
            in.pos = p + 1;
            cur().after_data = true;
        }
    }

    // ---- symbols ----
    int new_symbol(std::string name) {
        symbols.emplace_back();
        symbols.back().name = std::move(name);
        return (int)symbols.size() - 1;
    }
    int here() { const int s = new_label(); place(s); return s; }
    bool define_label(int i) {
        Symbol& s = symbols[i];
        if (s.def != Symbol::Undefined) return fail("symbol `" + s.name + "' is already defined");
        place(i);
        return true;
    }
    int name_ref(std::string_view n) { // for a use in an expression
        const int i = symbol(n);
        Symbol& s = symbols[i];
        s.used = true;
        if (s.def == Symbol::Undefined) s.unsized_ref = true;
        return s.def == Symbol::Equ && s.current >= 0 ? s.current : i;
    }
    // sym = v. Uses in between two assignments keep the value they saw, which is why there is a copy per assignment.
    bool assign(int i, const Val& v, bool only_once) {
        if (symbols[i].def == Symbol::Label || symbols[i].def == Symbol::Common || (only_once && symbols[i].def != Symbol::Undefined)) return fail("symbol `" + symbols[i].name + "' is already defined");
        if (symbols[i].def == Symbol::Equ && symbols[i].unsized_ref) return fail("symbol `" + symbols[i].name + "' is used before its first of several values");
        Symbol copy;
        copy.def = Symbol::Equ;
        copy.a = v;
        copy.alias_of = i;
        symbols.push_back(copy);
        Symbol& s = symbols[i];
        s.def = Symbol::Equ;
        s.op = O_NONE;
        s.a = v;
        s.reg = false;
        s.current = (int)symbols.size() - 1;
        return true;
    }

    // What an expression comes down to: c, plus a place in a section, an undefined symbol or nothing.
    struct Result {
        bool    ok = true;
        int64_t c = 0;
        enum Kind : uint8_t { Abs, Place, Ext } kind = Abs;
        int64_t base = 0;                      // Place: the section, or before the layout the fragment
        int     sym = -1;                      // the symbol a relocation would name
        bool    reg = false;                   // a register
        bool    sub = false;                   // there's a second place to subtract
        int64_t sub_c = 0, sub_base = 0;
    };
    bool laid_out = false;                     // addresses are known (during layout, the current guess)

    Result resolve_symbol(int i, int depth) {
        Result r;
        if (depth > 200) { r.ok = false; return r; }
        const Symbol& s = symbols[i];
        r.sym = i;
        switch (s.def) {
            case Symbol::Label:
                r.kind = Result::Place;
                r.c = laid_out ? address(s) : s.off;
                r.base = laid_out ? segs[s.seg].section : (int64_t)s.seg << 32 | s.frag;
                return r;
            case Symbol::Equ: {
                if (s.op == O_NONE) {
                    Result v = resolve(s.a, depth + 1);
                    if (v.kind != Result::Abs) {
                        const int named = s.alias_of >= 0 ? s.alias_of : i;
                        // A relocation names the alias itself if others can see it, and it still means this.
                        if (s.a.c == 0 && !symbols[named].name.empty() && (symbols[named].current == i || named == i) && symbols[named].bind != STB_LOCAL && v.kind == Result::Place) v.sym = named;
                    }
                    return v;
                }
                const Result a = resolve(s.a, depth + 1), b = s.op >= O_NEG ? Result() : resolve(s.b, depth + 1);
                return compute(s.op, a, b);
            }
            default:
                r.kind = Result::Ext;
                r.base = i;
                r.reg = s.reg;
                return r;
        }
    }
    uint32_t address(const Symbol& s) const {
        const Seg& g = segs[s.seg];
        const Frag& f = g.frags[s.frag];
        return g.base + f.addr + (s.off - f.start);
    }
    static Result compute(Op op, const Result& a, const Result& b) {
        Result r;
        r.ok = a.ok && b.ok;
        const bool same = a.kind == b.kind && a.kind != Result::Abs && a.base == b.base && !a.sub && !b.sub;
        if (a.reg && b.reg && (op == O_EQ || op == O_NE)) { r.c = -(same == (op == O_EQ)); return r; }
        if (op == O_SUB && same) { r.c = a.c - b.c; return r; }
        if (op == O_ADD && a.kind == Result::Abs && !a.sub) { r = b; r.ok = a.ok && b.ok; r.c += a.c; return r; }
        if ((op == O_ADD || op == O_SUB) && b.kind == Result::Abs && !b.sub) { r = a; r.ok = a.ok && b.ok; r.c += op == O_ADD ? b.c : -b.c; return r; }
        if (!(op >= O_EQ && op <= O_GE && same) && (a.kind != Result::Abs || b.kind != Result::Abs || a.sub || b.sub)) { r.ok = false; return r; }
        const int64_t x = a.c, y = b.c;
        switch (op) {
            case O_MUL: r.c = (int64_t)((uint64_t)x * (uint64_t)y); break;
            case O_DIV: if (!y) r.ok = false; else r.c = y == -1 ? (int64_t)(0 - (uint64_t)x) : x / y; break;
            case O_MOD: if (!y) r.ok = false; else r.c = y == -1 ? 0 : x % y; break;
            case O_SHL: r.c = (uint64_t)y > 63 ? 0 : (int64_t)((uint64_t)x << y); break;
            case O_SHR: r.c = (uint64_t)y > 63 ? 0 : (int64_t)((uint64_t)x >> y); break;
            case O_OR: r.c = x | y; break; case O_ORNOT: r.c = x | ~y; break; case O_XOR: r.c = x ^ y; break; case O_AND: r.c = x & y; break;
            case O_ADD: r.c = (int64_t)((uint64_t)x + (uint64_t)y); break; case O_SUB: r.c = (int64_t)((uint64_t)x - (uint64_t)y); break;
            // Comparisons give -1 for true, the logical operators 1.
            case O_EQ: r.c = -(x == y); break; case O_NE: r.c = -(x != y); break; case O_LT: r.c = -(x < y); break; case O_LE: r.c = -(x <= y); break; case O_GT: r.c = -(x > y); break; case O_GE: r.c = -(x >= y); break;
            case O_ANDAND: r.c = x && y; break; case O_OROR: r.c = x || y; break;
            case O_NEG: r.c = (int64_t)(0 - (uint64_t)x); break; case O_NOT: r.c = ~x; break; case O_LNOT: r.c = !x; break;
            case O_NONE: break;
        }
        return r;
    }
    Result resolve(const Val& v, int depth = 0) {
        Result r;
        if (v.sym >= 0) r = resolve_symbol(v.sym, depth);
        r.c += v.c;
        if (v.sub >= 0 && r.ok) {
            const Result s = resolve_symbol(v.sub, depth);
            if (!s.ok || s.sub) r.ok = false;
            else if (s.kind == Result::Abs) r.c -= s.c;
            else if (r.kind == s.kind && r.base == s.base && !r.sub) { r.c -= s.c; r.kind = Result::Abs; r.sym = -1; }
            else if (s.kind == Result::Place && !r.sub) { r.sub = true; r.sub_c = s.c; r.sub_base = s.base; }
            else r.ok = false;
        }
        return r;
    }
    bool constant(const Val& v, int64_t& c) {
        if (v.mod) return false;
        const Result r = resolve(v);
        c = r.c;
        return r.ok && r.kind == Result::Abs && !r.sub;
    }

    // ---- expressions ----
    struct Scan { std::string_view s; size_t p = 0; void ws() { while (p < s.size() && space(s[p])) p++; } char peek() { ws(); return p < s.size() ? s[p] : 0; } };

    static int precedence(Op o) { return o <= O_SHR ? 5 : o <= O_AND ? 4 : o <= O_SUB ? 3 : o <= O_GE ? 2 : o == O_ANDAND ? 1 : 0; }
    static Op binary_op(Scan& k, int& len) {
        k.ws();
        const char c = k.p < k.s.size() ? k.s[k.p] : 0, d = k.p + 1 < k.s.size() ? k.s[k.p + 1] : 0;
        len = 1;
        switch (c) {
            case '*': return O_MUL; case '/': return O_DIV; case '%': return O_MOD; case '^': return O_XOR; case '+': return O_ADD; case '-': return O_SUB;
            case '<': if (d == '<') { len = 2; return O_SHL; } if (d == '=') { len = 2; return O_LE; } if (d == '>') { len = 2; return O_NE; } return O_LT;
            case '>': if (d == '>') { len = 2; return O_SHR; } if (d == '=') { len = 2; return O_GE; } return O_GT;
            case '=': if (d == '=') { len = 2; return O_EQ; } return O_NONE;
            case '!': if (d == '=') { len = 2; return O_NE; } return O_ORNOT;
            case '&': if (d == '&') { len = 2; return O_ANDAND; } return O_AND;
            case '|': if (d == '|') { len = 2; return O_OROR; } return O_OR;
        }
        return O_NONE;
    }
    bool combine(Op op, Val& a, const Val& b) {
        int64_t x, y;
        const bool ca = a.is_const() && !a.mod, cb = b.is_const() && !b.mod;
        if (op == O_ADD && cb) { a.c += b.c; return true; }
        if (op == O_SUB && cb) { a.c -= b.c; return true; }
        if (op == O_ADD && ca) { const int64_t c = a.c; a = b; a.c += c; return true; }
        if (a.mod || b.mod) return fail("`@' can't be used in this expression");
        if (op == O_SUB && a.sub < 0 && b.sub < 0) {
            Val v = a;
            v.sub = b.sym;
            v.c -= b.c;
            if (a.sym >= 0 && constant(v, x)) { a = Val{}; a.c = x; } else a = v; // labels with only fixed bytes in between
            return true;
        }
        if (op == O_ADD && ((a.sub < 0) != (b.sub < 0)) && (a.sym < 0) != (b.sym < 0)) { a.c += b.c; if (a.sym < 0) a.sym = b.sym; if (a.sub < 0) a.sub = b.sub; return true; }
        if (constant(a, x) && constant(b, y)) {
            Result ra, rb;
            ra.c = x; rb.c = y;
            const Result r = compute(op, ra, rb);
            if (!r.ok) return fail("division by zero");
            a = Val{};
            a.c = r.c;
            return true;
        }
        const int s = new_symbol({});
        symbols[s].def = Symbol::Equ;
        symbols[s].op = op;
        symbols[s].a = a;
        symbols[s].b = b;
        a = Val{};
        a.sym = s;
        return true;
    }
    bool expression(Scan& k, Val& v, int prec = 0) {
        if (!operand_value(k, v)) return false;
        for (;;) {
            int len;
            const Op op = binary_op(k, len);
            if (op == O_NONE || precedence(op) < prec) return true;
            k.p += len;
            Val r;
            if (!expression(k, r, precedence(op) + 1) || !combine(op, v, r)) return false;
        }
    }
    bool operand_value(Scan& k, Val& v) {
        v = Val{};
        const char c = k.peek();
        if (!c) return fail("missing expression");
        if (c == '(' || c == '[') {
            k.p++;
            if (!expression(k, v)) return false;
            if (k.peek() != (c == '(' ? ')' : ']')) return fail("missing `)'");
            k.p++;
            return modifier(k, v);
        }
        if (c == '-' || c == '~' || c == '+' || c == '!') {
            k.p++;
            if (!operand_value(k, v)) return false;
            if (c == '+') return true;
            if (v.mod) return fail("`@' can't be used in this expression");
            if (c == '-' && v.sub < 0) { std::swap(v.sym, v.sub); v.c = (int64_t)(0 - (uint64_t)v.c); return true; }
            int64_t x;
            if (constant(v, x)) { v = Val{}; v.c = c == '~' ? ~x : c == '-' ? -x : !x; return true; }
            const int s = new_symbol({});
            symbols[s].def = Symbol::Equ;
            symbols[s].op = c == '~' ? O_NOT : c == '-' ? O_NEG : O_LNOT;
            symbols[s].a = v;
            v = Val{};
            v.sym = s;
            return true;
        }
        if (digit(c)) return number(k, v);
        if (c == '\'') {
            unsigned char ch;
            if (k.p + 1 >= k.s.size()) return fail("bad character constant");
            if (k.s[k.p + 1] == '\\') { size_t q = k.p + 1; std::string t; if (!escape(k.s, q, t)) return false; ch = (unsigned char)t[0]; k.p = q; }
            else { ch = (unsigned char)k.s[k.p + 1]; k.p += 2; }
            if (k.p < k.s.size() && k.s[k.p] == '\'') k.p++;
            v.c = ch;
            return true;
        }
        if (c == '%') { // registers can be compared
            size_t e = k.p + 1;
            while (e < k.s.size() && name_char(k.s[e])) e++;
            const std::string n = lower(k.s.substr(k.p, e - k.p));
            if (!parse_reg(std::string_view(n).substr(1)).cls) return fail("bad expression");
            k.p = e;
            v.sym = symbol(n);
            symbols[v.sym].reg = true;
            return true;
        }
        if (c == '.' && (k.p + 1 >= k.s.size() || !name_char(k.s[k.p + 1]))) { k.p++; v.sym = here(); return true; }
        std::string n;
        if (!read_name(k, n)) return fail("bad expression");
        v.sym = name_ref(n);
        const Symbol& s = symbols[v.sym];
        if (s.def == Symbol::Equ && s.op == O_NONE && s.a.is_const() && !s.a.mod) { v = s.a; return true; }
        if (s.def == Symbol::Equ) { int64_t x; if (constant(v, x)) { v = Val{}; v.c = x; return true; } }
        return modifier(k, v);
    }
    bool modifier(Scan& k, Val& v) {
        if (k.p >= k.s.size() || k.s[k.p] != '@') return true;
        size_t e = ++k.p;
        while (e < k.s.size() && (name_char(k.s[e]) && k.s[e] != '.')) e++;
        const std::string m = lower(k.s.substr(k.p, e - k.p));
        static const struct { const char* n; Mod m; } MODS[] = {{"plt", MOD_PLT}, {"got", MOD_GOT}, {"gotoff", MOD_GOTOFF}, {"gotpcrel", MOD_GOTPCREL}, {"gotpcrel_norelax", MOD_GOTPCREL_NORELAX}, {"gotplt", MOD_GOTPLT}, {"pltoff", MOD_PLTOFF}, {"tpoff", MOD_TPOFF}, {"dtpoff", MOD_DTPOFF},
            {"gottpoff", MOD_GOTTPOFF}, {"tlsgd", MOD_TLSGD}, {"tlsld", MOD_TLSLD}, {"tlsdesc", MOD_TLSDESC}, {"tlscall", MOD_TLSCALL}, {"size", MOD_SIZE}};
        for (const auto& x : MODS) if (m == x.n) {
            v.mod = x.m;
            k.p = e;
            if (x.m >= MOD_TPOFF && x.m <= MOD_TLSCALL && v.sym >= 0) symbols[v.sym].type = STT_TLS;
            return true;
        }
        return fail("`@" + m + "' is not supported");
    }
    bool number(Scan& k, Val& v) {
        const std::string_view s = k.s;
        size_t p = k.p;
        const size_t st = p;
        uint64_t n = 0;
        if (s[p] == '0' && p + 1 < s.size() && (s[p + 1] == 'x' || s[p + 1] == 'X')) {
            p += 2;
            const size_t d0 = p;
            for (; p < s.size() && isxdigit((unsigned char)s[p]); p++) { if (n >> 60) return fail("the number doesn't fit in 64 bits"); n = n << 4 | (uint64_t)(digit(s[p]) ? s[p] - '0' : (s[p] | 32) - 'a' + 10); }
            if (p == d0) return fail("bad number");
        } else if (s[p] == '0' && p + 2 < s.size() && (s[p + 1] == 'b' || s[p + 1] == 'B') && (s[p + 2] == '0' || s[p + 2] == '1')) {
            for (p += 2; p < s.size() && (s[p] == '0' || s[p] == '1'); p++) n = n << 1 | (uint64_t)(s[p] - '0');
        } else {
            while (p < s.size() && digit(s[p])) p++;
            const bool label = p < s.size() && (s[p] == 'f' || s[p] == 'b' || s[p] == 'F' || s[p] == 'B') && (p + 1 >= s.size() || !name_char(s[p + 1]));
            const int base = !label && s[st] == '0' ? 8 : 10;
            for (size_t i = st; i < p; i++) {
                if (s[i] - '0' >= base) return fail("bad octal number");
                if (n > (UINT64_MAX - (uint64_t)(s[i] - '0')) / (uint64_t)base) return fail("the number doesn't fit in 64 bits");
                n = n * (uint64_t)base + (uint64_t)(s[i] - '0');
            }
            if (label) {
                const bool fwd = (s[p] | 32) == 'f';
                k.p = p + 1;
                if (fwd) {
                    auto it = fwd_labels.emplace((int)n, -1).first;
                    if (it->second < 0) it->second = new_symbol({});
                    v.sym = it->second;
                } else {
                    auto it = last_label.find((int)n);
                    if (it == last_label.end()) return fail("there is no label `" + std::to_string(n) + "' before this");
                    v.sym = it->second;
                }
                return true;
            }
        }
        while (p < s.size() && (s[p] == 'u' || s[p] == 'U' || s[p] == 'l' || s[p] == 'L')) p++; // C suffixes, as in constants shared with C headers
        if (p < s.size() && name_char(s[p]) && s[p] != '$') return fail("bad number");
        k.p = p;
        v.c = (int64_t)n;
        return true;
    }
    bool read_name(Scan& k, std::string& n) {
        k.ws();
        if (k.p < k.s.size() && k.s[k.p] == '"') return read_string(k, n);
        if (k.p >= k.s.size() || !name_start(k.s[k.p])) return false;
        const size_t st = k.p;
        while (k.p < k.s.size() && name_char(k.s[k.p])) k.p++;
        n.assign(k.s.substr(st, k.p - st));
        return true;
    }
    bool escape(std::string_view s, size_t& p, std::string& out) { // p at the backslash
        const char c = ++p < s.size() ? s[p] : 0;
        p++;
        switch (c) {
            case 'b': out += '\b'; return true; case 'f': out += '\f'; return true; case 'n': out += '\n'; return true; case 'r': out += '\r'; return true; case 't': out += '\t'; return true;
            case 'x': case 'X': { int v = 0; while (p < s.size() && isxdigit((unsigned char)s[p])) { v = v * 16 + (digit(s[p]) ? s[p] - '0' : (s[p] | 32) - 'a' + 10); p++; } out += (char)v; return true; }
        }
        if (c >= '0' && c <= '9') { int v = c - '0'; for (int i = 0; i < 2 && p < s.size() && digit(s[p]); i++) v = v * 8 + s[p++] - '0'; out += (char)v; return true; }
        if (c == '\\' || c == '"' || c == '\'') { out += c; return true; }
        return fail(std::string("unknown escape `\\") + c + "' in a string");
    }
    bool read_string(Scan& k, std::string& out) {
        if (k.peek() != '"') return fail("expected a string");
        k.p++;
        out.clear();
        while (k.p < k.s.size() && k.s[k.p] != '"') { if (k.s[k.p] == '\\') { if (!escape(k.s, k.p, out)) return false; } else out += k.s[k.p++]; }
        if (k.p >= k.s.size()) return fail("string without an end");
        k.p++;
        return true;
    }
    bool parse_value(std::string_view s, Val& v) {
        Scan k{s};
        if (!expression(k, v)) return false;
        if (k.peek()) return fail("unexpected `" + std::string(s.substr(k.p, 20)) + "'");
        return true;
    }
    bool parse_const(std::string_view s, int64_t& c) {
        Val v;
        if (!parse_value(s, v)) return false;
        return constant(v, c) || fail("`" + std::string(trim(s)) + "' has to be a constant that is known here");
    }

    // Splits at commas outside of strings and brackets.
    static std::vector<std::string_view> split(std::string_view s) {
        std::vector<std::string_view> r;
        s = trim(s);
        if (s.empty()) return r;
        int depth = 0;
        size_t st = 0;
        for (size_t i = 0; i < s.size(); i++) {
            const char c = s[i];
            if (c == '"') { i = skip_string(s, i) - 1; continue; }
            if (c == '\'' && i + 1 < s.size()) { i = skip_char(s, i) - 1; continue; }
            if (c == '(' || c == '[' || c == '{') depth++;
            else if (c == ')' || c == ']' || c == '}') depth--;
            else if (c == ',' && depth == 0) { r.push_back(trim(s.substr(st, i - st))); st = i + 1; }
        }
        r.push_back(trim(s.substr(st)));
        return r;
    }

    // ---- conditions, macros and repetition ----
    bool active() const { return cond.empty() || cond.back().on; }

    // Handles .if and its relatives. Returns false if `d` is none of them.
    bool condition(const std::string& d, std::string_view rest) {
        if (d.size() < 3 || (d[1] != 'i' && d[1] != 'e')) return false;
        const bool is_if = d[1] == 'i' && d[2] == 'f';
        if (is_if && !active()) { cond.push_back({false, true, false, false}); return true; }
        if (is_if) {
            const std::string k = d.substr(3);
            bool v = false;
            int64_t c = 0;
            if (k.empty() || k == "eq" || k == "ne" || k == "ge" || k == "gt" || k == "le" || k == "lt") {
                if (!parse_const(rest, c)) return true;
                v = k == "eq" ? c == 0 : k == "ge" ? c >= 0 : k == "gt" ? c > 0 : k == "le" ? c <= 0 : k == "lt" ? c < 0 : c != 0;
            } else if (k == "def" || k == "ndef" || k == "notdef") {
                Scan s{rest};
                std::string n;
                if (!read_name(s, n)) { fail("expected a symbol"); return true; }
                auto it = names.find(n);
                v = (it != names.end() && symbols[it->second].def != Symbol::Undefined) == (k == "def");
            } else if (k == "b" || k == "nb") v = trim(rest).empty() == (k == "b");
            else if (k == "c" || k == "nc") {
                const auto a = split_first(rest);
                v = (trim(a.first) == trim(a.second)) == (k == "c");
            } else if (k == "eqs" || k == "nes") {
                Scan s{rest};
                std::string a, b;
                if (!read_string(s, a)) return true;
                if (s.peek() != ',') { fail("expected two strings"); return true; }
                s.p++;
                if (!read_string(s, b)) return true;
                v = (a == b) == (k == "eqs");
            } else return false;
            cond.push_back({v, v, true, false});
            return true;
        }
        if (d == ".else" || d == ".elseif") {
            if (cond.empty() || cond.back().was_else) { fail("`" + d + "' without `.if'"); return true; }
            Cond c = cond.back();
            if (d == ".else") { c.on = c.outer && !c.done; c.was_else = true; }
            else if (!c.outer || c.done) c.on = false;
            else {
                int64_t v = 0;
                if (!parse_const(rest, v)) return true;
                c.on = v != 0;
            }
            c.done |= c.on;
            cond.back() = c;
            return true;
        }
        if (d == ".endif") {
            if (cond.empty()) fail("`.endif' without `.if'"); else cond.pop_back();
            return true;
        }
        return false;
    }
    static std::pair<std::string_view, std::string_view> split_first(std::string_view s) { // at the first comma outside of strings
        for (size_t i = 0; i < s.size(); i++) {
            if (s[i] == '"') i = skip_string(s, i) - 1;
            else if (s[i] == ',') return {s.substr(0, i), s.substr(i + 1)};
        }
        return {s, {}};
    }

    // The text up to the statement that closes the block just opened.
    bool block(const char* what, std::string& body) {
        Input& in = inputs.back();
        const bool mac = !strcmp(what, ".macro");
        const size_t st = in.pos;
        int depth = 1;
        while (in.pos < in.text.size()) {
            const size_t s = in.pos, e = statement_end(in.text, s);
            std::string_view t = trim(std::string_view(in.text).substr(s, e - s));
            if (e < in.text.size() && in.text[e] == '\n') in.line++;
            in.pos = std::min(e + 1, in.text.size());
            size_t n = 0;
            while (n < t.size() && !space(t[n])) n++;
            const std::string w = lower(t.substr(0, n));
            if (mac ? w == ".macro" : w == ".rept" || w == ".irp" || w == ".irpc") depth++;
            else if (mac ? w == ".endm" : w == ".endr") {
                if (--depth == 0) { body.assign(in.text, st, s - st); return true; }
            }
        }
        return fail(std::string("`") + what + "' without its end");
    }

    // Replaces \name, \@ and \() in the body of a macro.
    static std::string substitute(const std::string& body, const std::vector<Param>& params, const std::vector<std::string>& vals, int calls) {
        std::string out;
        out.reserve(body.size() + 64);
        for (size_t i = 0; i < body.size();) {
            const char c = body[i];
            if (c != '\\') { out += c; i++; continue; }
            i++;
            const char d = i < body.size() ? body[i] : 0;
            if (d == '@') { out += std::to_string(calls); i++; continue; }
            if (d == '(') { for (i++; i < body.size() && body[i] != ')'; i++) out += body[i]; i++; continue; }
            size_t e = i;
            if (name_start(d)) while (e < body.size() && name_char(body[e])) e++;
            const std::string_view n(body.data() + i, e - i);
            size_t k = 0;
            while (k < params.size() && n != params[k].name) k++;
            if (!n.empty() && k < params.size()) out += vals[k];
            else { out += '\\'; out += n; }
            i = e;
        }
        return out;
    }

    // Whether white space next to this character separates two arguments; next to an operator it doesn't.
    static bool word_char(char c) { return name_char(c) || c == '%' || c == '-' || c == '*' || c == '(' || c == '[' || c == '{' || c == '}' || c == '"' || c == '\'' || c == '\\' || c == '@' || c == '?'; }

    static std::string tidy(std::string_view s) { // without the white space that separates nothing
        std::string r;
        s = trim(s);
        for (size_t i = 0; i < s.size();) {
            if (s[i] == '"') { const size_t e = skip_string(s, i); r += s.substr(i, e - i); i = e; continue; }
            if (!space(s[i])) { r += s[i++]; continue; }
            while (i < s.size() && space(s[i])) i++;
            if (!r.empty() && word_char(r.back()) && word_char(s[i])) r += ' ';
        }
        return r;
    }

    // One argument of a macro, .irp or .irpc. Every comma ends it, even one in parentheses.
    bool argument(Scan& k, std::string& out) {
        out.clear();
        k.ws();
        if (k.p < k.s.size() && k.s[k.p] == '"') { // the quotes only group
            const size_t e = skip_string(k.s, k.p);
            out.assign(k.s.substr(k.p + 1, e - k.p - 2));
            k.p = e;
            return true;
        }
        int depth = 0;
        while (k.p < k.s.size()) {
            const char c = k.s[k.p];
            if (c == ',') break;
            if (space(c)) {
                size_t n = k.p;
                while (n < k.s.size() && space(k.s[n])) n++;
                if (n >= k.s.size() || k.s[n] == ',') { k.p = n; break; }
                const bool sep = !out.empty() && word_char(out.back()) && word_char(k.s[n]);
                if (sep && depth == 0) { k.p = n; break; }
                if (sep) out += ' ';
                k.p = n;
                continue;
            }
            if (c == '"') { const size_t e = skip_string(k.s, k.p); out += k.s.substr(k.p, e - k.p); k.p = e; continue; }
            if (c == '(' || c == '[') depth++;
            if ((c == ')' || c == ']') && depth) depth--;
            out += c;
            k.p++;
        }
        return true;
    }

    bool define_macro(std::string_view rest) {
        Scan k{rest};
        std::string n;
        k.ws();
        while (k.p < k.s.size() && !space(k.s[k.p]) && k.s[k.p] != ',' && k.s[k.p] != '(') n += k.s[k.p++];
        if (n.empty()) return fail("`.macro' without a name");
        Macro m;
        for (;;) {
            char c = k.peek();
            if (c == ',') { k.p++; c = k.peek(); }
            if (!c) break;
            Param p;
            if (!read_name(k, p.name)) return fail("bad parameter of macro `" + n + "'");
            if (k.peek() == ':') {
                k.p++;
                std::string q;
                if (!read_name(k, q) || (q != "req" && q != "vararg")) return fail("unknown kind of parameter `" + q + "'");
                (q == "req" ? p.req : p.vararg) = true;
            }
            if (k.peek() == '=') { k.p++; if (!argument(k, p.dflt)) return false; }
            m.params.push_back(p);
        }
        if (!block(".macro", m.body)) return false;
        n = lower(n);
        if (macros.count(n)) return fail("macro `" + n + "' is already defined");
        macros.emplace(n, std::move(m));
        return true;
    }

    bool call_macro(const std::string& name, const Macro& m, std::string_view rest) {
        if (inputs.size() > 200) return fail("macros are nested too deeply");
        std::vector<std::string> vals(m.params.size());
        std::vector<bool> given(m.params.size());
        Scan k{rest};
        size_t next = 0;
        bool first = true;
        while (k.peek()) {
            if (!first && k.s[k.p] == ',') { k.p++; if (!k.peek() && next >= m.params.size()) break; }
            first = false;
            Scan q = k;
            std::string n, v;
            size_t i;
            q.ws();
            if (q.p < q.s.size() && q.s[q.p] != '"' && read_name(q, n) && q.peek() == '=') {
                for (i = 0; i < m.params.size() && m.params[i].name != n; i++) {}
                if (i == m.params.size()) return fail("macro `" + name + "' has no parameter `" + n + "'");
                k.p = q.p + 1;
                next = i + 1;
            } else {
                i = next++;
                if (i >= m.params.size()) return fail("too many arguments for macro `" + name + "'");
            }
            if (m.params[i].vararg) { v = tidy(k.s.substr(k.p)); k.p = k.s.size(); }
            else if (!argument(k, v)) return false;
            vals[i] = v;
            given[i] = !v.empty();
        }
        for (size_t i = 0; i < vals.size(); i++) if (!given[i]) {
            if (m.params[i].req) return fail("macro `" + name + "' needs a value for `" + m.params[i].name + "'");
            vals[i] = m.params[i].dflt;
        }
        push_input(substitute(m.body, m.params, vals, macro_calls++), {}, line, true);
        return true;
    }

    bool repeat(const std::string& d, std::string_view rest) {
        std::string body, out;
        if (d == ".rept") {
            int64_t n = 0;
            if (!parse_const(rest, n)) return false;
            if (!block(".rept", body)) return false;
            if (n < 0) n = 0;
            if ((uint64_t)n * (body.size() + 1) > 1u << 28) return fail("`.rept' is too large");
            for (int64_t i = 0; i < n; i++) out += body;
        } else {
            Scan k{rest};
            Param p;
            if (!read_name(k, p.name)) return fail("`" + d + "' without a name");
            if (k.peek() == ',') k.p++;
            if (!block(d.c_str(), body)) return false;
            std::vector<std::string> vals;
            if (d == ".irpc") { for (char c : k.s.substr(k.p)) if (!space(c) && c != '"') vals.emplace_back(1, c); }
            else while (k.peek()) {
                std::string v;
                if (!argument(k, v)) return false;
                vals.push_back(v);
                if (k.peek() == ',') { k.p++; if (!k.peek()) vals.emplace_back(); }
            }
            if (vals.empty()) vals.emplace_back();
            for (const auto& v : vals) out += substitute(body, {p}, {v}, macro_calls);
        }
        push_input(std::move(out), {}, line, true);
        inputs.back().macro = true;
        return true;
    }

    // ---- statements ----
    bool statement(const std::string& st) {
        cur_text.assign(trim(st));
        std::string_view s = cur_text;
        if (!active()) {
            size_t n = 0;
            while (n < s.size() && !space(s[n])) n++;
            if (s[0] == '.') condition(lower(s.substr(0, n)), s.substr(n));
            return error.empty();
        }
        // labels
        for (;;) {
            size_t e = 0;
            if (s.empty()) return true;
            if (digit(s[0])) { while (e < s.size() && digit(s[e])) e++; }
            else if (name_start(s[0])) { while (e < s.size() && name_char(s[e])) e++; }
            else if (s[0] == '"') e = skip_string(s, 0);
            else break;
            size_t c = e;
            while (c < s.size() && space(s[c])) c++;
            if (c < s.size() && s[c] == ':') {
                if (digit(s[0])) {
                    const int n = atoi(std::string(s.substr(0, e)).c_str());
                    auto it = fwd_labels.find(n);
                    int sym = it == fwd_labels.end() ? -1 : it->second;
                    if (it != fwd_labels.end()) it->second = -1;
                    if (sym < 0) sym = new_symbol({});
                    place(sym);
                    last_label[n] = sym;
                } else {
                    Scan k{s};
                    std::string n;
                    read_name(k, n);
                    if (!define_label(symbol(n))) return false;
                }
                s = trim(s.substr(c + 1));
                continue;
            }
            if (c < s.size() && s[c] == '=' && !digit(s[0])) { // sym = value, sym == value
                const bool once = c + 1 < s.size() && s[c + 1] == '=';
                return set_symbol(s.substr(0, e), s.substr(c + 1 + once), once);
            }
            break;
        }
        size_t n = 0;
        while (n < s.size() && !space(s[n])) n++;
        const std::string word = lower(s.substr(0, n));
        const std::string_view rest = trim(s.substr(n));
        if (word[0] == '.' && condition(word, rest)) return error.empty();
        const auto m = macros.find(word);
        if (m != macros.end()) return call_macro(word, m->second, rest);
        if (const size_t par = word.find('('); par != std::string::npos && par) { // MACRO(argument)
            const auto m2 = macros.find(word.substr(0, par));
            if (m2 != macros.end()) return call_macro(m2->first, m2->second, s.substr(par));
        }
        if (word[0] == '.') return directive(word, rest);
        return instruction(s);
    }

    bool set_symbol(std::string_view name, std::string_view value, bool once) {
        name = trim(name);
        value = trim(value);
        if (name == ".") return directive(".org", value);
        Scan k{name};
        std::string n;
        if (!read_name(k, n)) return fail("expected a symbol");
        const int i = symbol(n);
        if (const Reg r = reg_token(value); r.cls || value.substr(0, 1) == "%") { // another name for a register
            if (!r.cls) return fail("bad register `" + std::string(value) + "'");
            const std::string rn = value[0] == '%' ? lower(value.substr(1)) : symbols[names.find(value)->second].reg_name;
            Val v;
            if (!assign(i, v, once)) return false;
            symbols[i].reg = true;
            symbols[i].reg_name = rn;
            return true;
        }
        Val v;
        if (!parse_value(value, v)) return false;
        int64_t c;
        if (constant(v, c)) { v = Val{}; v.c = c; }
        return assign(i, v, once);
    }

    // ---- instructions ----
    Reg reg_token(std::string_view s) { // %name, or a symbol that stands for a register
        s = trim(s);
        if (s.empty()) return {};
        if (s[0] == '%') {
            std::string n;
            for (char c : s.substr(1)) if (!space(c)) n += c;
            return parse_reg(lower(n));
        }
        auto it = names.find(s);
        return it != names.end() && symbols[it->second].reg ? parse_reg(symbols[it->second].reg_name) : Reg{};
    }

    // Takes the trailing {%k1}, {z}, {1to8}, {sae}.. off an operand.
    bool decorations(std::string_view& s, Operand& o, Insn& in) {
        while (!s.empty() && s.back() == '}') {
            const size_t b = s.rfind('{');
            if (b == std::string_view::npos) return fail("missing `{'");
            const std::string d = lower(trim(s.substr(b + 1, s.size() - b - 2)));
            s = trim(s.substr(0, b));
            if (d == "z") o.zero = true;
            else if (d.size() == 3 && d[0] == '%' && d[1] == 'k' && d[2] >= '1' && d[2] <= '7') o.mask = d[2] - '0';
            else if (d.substr(0, 3) == "1to") {
                const int n = atoi(d.c_str() + 3);
                if (n != 2 && n != 4 && n != 8 && n != 16 && n != 32) return fail("unknown broadcast `{" + d + "}'");
                o.bcast = (uint8_t)n;
            } else {
                static const struct { const char* n; Rounding r; } R[] = {{"rn-sae", RND_RN}, {"rd-sae", RND_RD}, {"ru-sae", RND_RU}, {"rz-sae", RND_RZ}, {"sae", RND_SAE}};
                bool found = false;
                for (const auto& r : R) if (d == r.n) { in.rnd = r.r; found = true; }
                if (!found) return fail("`{" + d + "}' is not supported");
            }
        }
        return true;
    }

    bool operand(std::string_view s, Operand& o, Insn& in) {
        s = trim(s);
        if (!decorations(s, o, in)) return false;
        if (s.empty()) return true; // {sae} on its own
        if (s[0] == '*') { o.star = true; s = trim(s.substr(1)); if (s.empty()) return fail("missing operand"); }
        if (s[0] == '$') { o.kind = Operand::Imm; return parse_value(s.substr(1), o.val); }
        if (s[0] == '%') {
            const size_t c = s.find(':');
            if (c == std::string_view::npos || s.find('(') < c) {
                const Reg r = reg_token(s);
                if (r.cls) { o.kind = Operand::RegOp; o.reg = r; return true; }
                if (s.find('(') == std::string_view::npos || s.substr(0, 3) == "%st") return fail("bad register `" + std::string(s) + "'");
                return fail("bad operand `" + std::string(s) + "'");
            }
            const Reg r = reg_token(s.substr(0, c));
            if (r.cls != RC_SEG) return fail("bad segment register `" + std::string(s.substr(0, c)) + "'");
            o.seg = r.num + 1;
            s = trim(s.substr(c + 1));
            if (!s.empty() && s[0] == '*') { o.star = true; s = trim(s.substr(1)); }
            if (s.empty()) return fail("missing operand");
        } else if (const Reg r = reg_token(s); r.cls) { o.kind = Operand::RegOp; o.reg = r; return true; }
        o.kind = Operand::Mem;
        std::string_view disp = s;
        if (s.back() == ')') {
            int depth = 0;
            size_t b = s.size();
            while (b-- > 0) { if (s[b] == ')') depth++; else if (s[b] == '(' && --depth == 0) break; }
            if (b == std::string_view::npos) return fail("missing `('");
            const std::string_view inner = trim(s.substr(b + 1, s.size() - b - 2));
            const auto parts = split(inner);
            if (!inner.empty() && (inner[0] == '%' || inner[0] == ',' || reg_token(parts[0]).cls)) {
                disp = trim(s.substr(0, b));
                if (parts.size() > 3) return fail("bad memory operand `" + std::string(s) + "'");
                if (!parts[0].empty()) { o.base = reg_token(parts[0]); if (!o.base.cls) return fail("bad register `" + std::string(parts[0]) + "'"); }
                if (parts.size() > 1 && !parts[1].empty()) { o.index = reg_token(parts[1]); if (!o.index.cls) return fail("bad register `" + std::string(parts[1]) + "'"); }
                if (parts.size() > 2 && !parts[2].empty()) {
                    int64_t c;
                    if (!parse_const(parts[2], c)) return false;
                    if (c != 1 && c != 2 && c != 4 && c != 8) return fail("the scale of a memory operand has to be 1, 2, 4 or 8");
                    o.scale = c == 8 ? 3 : (uint8_t)(c >> 1);
                }
                const Reg &r = o.base, &x = o.index;
                const bool vx = x.cls >= RC_X && x.cls <= RC_Z;
                const bool good = (!r.cls || r.cls == RC_IP || (r.cls >= RC_W && r.cls <= RC_Q)) && (!x.cls || vx || (x.cls >= RC_W && x.cls <= RC_Q && !(x.cls != RC_W && x.num == 4))) && !(r.cls == RC_IP && x.cls) &&
                    !(r.cls && x.cls && !vx && r.cls != x.cls) && !(r.cls == RC_IP && mode != 64);
                if (!good) return fail("`" + std::string(s) + "' is not a memory operand");
            }
        }
        if (!disp.empty()) { o.has_disp = true; return parse_value(disp, o.val); }
        return o.base.cls || o.index.cls || fail("missing operand");
    }

    static uint8_t mode_data_prefix(const std::string& p, int mode) { return (p == "data16" && mode != 16) || (p == "data32" && mode == 16) ? 0x66 : 0; }

    // Prefixes may stand in front of an instruction or on their own.
    bool prefix(const std::string& p, Insn& in, bool& is_prefix) {
        is_prefix = true;
        auto put = [&](uint8_t& slot, uint8_t v) { if (slot) return fail("two prefixes of the same kind"); slot = v; return true; };
        static const struct { const char* n; uint8_t v; } SEG[] = {{"es", 0x26}, {"cs", 0x2E}, {"ss", 0x36}, {"ds", 0x3E}, {"fs", 0x64}, {"gs", 0x65}, {"notrack", 0x3E}};
        for (const auto& s : SEG) if (p == s.n) return put(in.seg, s.v);
        if (p == "lock") return put(in.lock, 0xF0);
        if (p == "rep" || p == "repe" || p == "repz" || p == "xrelease") return put(in.rep, 0xF3);
        if (p == "repne" || p == "repnz" || p == "xacquire") return put(in.rep, 0xF2);
        if (p == "data16" || p == "data32") { const uint8_t v = mode_data_prefix(p, mode); return v ? put(in.data, v) : fail("`" + p + "' is not supported in " + std::to_string(mode) + "-bit mode"); }
        if (p == "addr32" || p == "addr16") return (p == "addr32") != (mode == 32) && !(p == "addr16" && mode != 32) ? put(in.addr, 0x67) : fail("`" + p + "' is not supported in " + std::to_string(mode) + "-bit mode");
        if (p.substr(0, 3) == "rex" && (p.size() == 3 || p[3] == '.' || p == "rex64")) {
            uint8_t v = 0x40;
            if (p == "rex64") v = 0x48;
            else for (char c : p.substr(std::min<size_t>(4, p.size()))) { if (c == 'w') v |= 8; else if (c == 'r') v |= 4; else if (c == 'x') v |= 2; else if (c == 'b') v |= 1; else return fail("unknown prefix `" + p + "'"); }
            return mode == 64 ? put(in.rex, v) : fail("`" + p + "' needs 64-bit mode");
        }
        if (p[0] == '{') {
            if (p == "{vex}" || p == "{vex2}") in.vex = true; else if (p == "{vex3}") in.vex = in.vex3 = true; else if (p == "{evex}") in.evex = true; else if (p == "{disp8}") in.disp8 = true;
            else if (p == "{disp32}") in.disp32 = true; else if (p == "{load}") in.load = true; else if (p == "{store}") in.store = true; else if (p == "{rex}") return put(in.rex, 0x40);
            else return fail("`" + p + "' is not supported");
            return true;
        }
        is_prefix = false;
        return true;
    }

    bool instruction(std::string_view s) {
        Insn in;
        in.mode = (uint8_t)mode;
        std::string mn;
        bool any = false;
        for (;;) {
            size_t n = 0;
            if (!s.empty() && s[0] == '{') { n = s.find('}'); n = n == std::string_view::npos ? s.size() : n + 1; }
            else while (n < s.size() && !space(s[n]) && s[n] != '{') n++;
            mn = lower(s.substr(0, n));
            bool is = false;
            if (!mn.empty() && !prefix(mn, in, is)) return false;
            if (!is) break;
            any = true;
            s = trim(s.substr(n));
            const auto m = macros.find(lower(s.substr(0, std::min(s.find(' '), s.size()))));
            if (m != macros.end()) return fail("a prefix in front of a macro is not supported");
        }
        cur().after_data = false;
        if (mn.empty()) { // only prefixes, for the next statement
            if (in.seg && in.seg != 0x3E && in.seg != 0x2E) return fail("missing instruction");
            if (in.vex || in.evex || in.disp8 || in.disp32 || in.load || in.store) return fail("missing instruction");
            for (uint8_t p : {in.seg, in.addr, in.data, in.rep, in.lock, in.rex}) if (p) byte(p);
            return any;
        }
        if (!name_start(mn[0])) return fail("no such instruction: `" + mn + "'");
        const std::string_view rest = trim(s.substr(mn.size()));
        uint8_t hint = 0;
        const size_t comma = mn.find(',');
        if (comma != std::string::npos) { // jcc,pt and jcc,pn
            const std::string h = mn.substr(comma);
            if (h == ",pt") hint = 0x3E; else if (h == ",pn") hint = 0x2E;
            if (!hint || mn[0] != 'j' || in.seg) return fail("no such instruction: `" + mn + "'");
            mn.resize(comma);
            in.seg = hint;
        }
        in.mn = mn;
        std::vector<std::string_view> ops = split(rest);
        for (const auto& o : ops) if (o.empty()) return fail("missing operand");
        bool done = false;
        if (!branch(in, ops, done)) return false;
        if (done) return true;
        if (hint) return fail("no such instruction: `" + mn + "'");
        for (const auto& o : ops) {
            if (in.n == 5) return fail("too many operands");
            if (!operand(o, in.op[in.n], in)) return false;
            if (in.op[in.n].kind != Operand::None) in.n++;
            else if (in.op[in.n].mask || in.op[in.n].zero || in.op[in.n].bcast) return fail("missing operand");
        }
        Code c;
        if (!encode_insn(in, c)) return fail(c.err);
        if (!c.warn.empty()) warn(c.warn);
        emit_code(c);
        return true;
    }
    void emit_code(const Code& c) {
        const uint32_t at = pos();
        bytes(c.b, c.n);
        for (int i = 0; i < c.nfix; i++) add_fix(c.fix[i], at + c.fix[i].off, c.fix[i].pcrel ? at + c.n : at + c.fix[i].off);
    }

    // Jumps and calls to a label
    bool branch(Insn& in, const std::vector<std::string_view>& ops, bool& done) {
        const std::string mn(in.mn);
        enum { JMP, JCC, CALL, SHORT, XBEGIN } kind;
        int cc = -1;
        uint8_t op = 0, addr = 0;
        bool wide = false; // a 32-bit target in 16-bit mode
        if (mn == "jmp" || (mn == "jmpq" && mode == 64)) kind = JMP;
        else if (mn == "call" || (mn == "callq" && mode == 64)) kind = CALL;
        else if (mn == "calll" && mode != 64) { kind = CALL; wide = mode == 16; }
        else if (mn == "jmpl" && mode != 64) { kind = JMP; wide = mode == 16; }
        else if (mn == "xbegin") kind = XBEGIN;
        else if (mn == "loop" || mn == "loope" || mn == "loopz" || mn == "loopne" || mn == "loopnz") { kind = SHORT; op = mn == "loop" ? 0xE2 : mn == "loope" || mn == "loopz" ? 0xE1 : 0xE0; }
        else if (mn == "jrcxz" || mn == "jecxz" || mn == "jcxz") {
            kind = SHORT; op = 0xE3;
            const int bits = mn == "jrcxz" ? 64 : mn == "jecxz" ? 32 : 16;
            if (bits != mode) addr = 0x67;
            if ((bits == 64) != (mode == 64) && !(bits == 32 && mode == 64)) return fail("`" + mn + "' is not supported in " + std::to_string(mode) + "-bit mode");
        } else if (mn[0] == 'j' && (cc = cond_code(std::string_view(mn).substr(1))) >= 0) kind = JCC;
        else return true;
        if (ops.size() != 1) return ops.empty() ? fail("number of operands mismatch for `" + mn + "'") : true;
        if (ops[0][0] == '*') return kind == JMP || kind == CALL ? true : fail("operand type mismatch for `" + mn + "'");
        if (ops[0].find('%') != std::string_view::npos || ops[0][0] == '$') return fail(kind == JMP || kind == CALL ? "indirect `" + mn + "' without `*'" : "operand type mismatch for `" + mn + "'");
        done = true;
        Val v;
        if (!parse_value(ops[0], v)) return false;
        if (kind == CALL) in.seg = in.addr = 0; // they mean nothing here, and GNU as leaves them out too
        if (addr) in.addr = addr;
        if (wide) in.data = 0x66;
        else if (in.data && kind != CALL) return fail("this prefix can't be used with `" + mn + "'");
        for (uint8_t p : {in.seg, in.addr, in.data, in.rep, in.lock, in.rex}) if (p) byte(p);
        Fix f;
        f.val = v;
        f.pcrel = true;
        f.sign = true;
        const int near = mode == 16 && !wide ? 2 : 4;
        if (kind == JMP || kind == JCC) {
            if (wide) { byte(0xE9); f.size = 4; const uint32_t at = pos(); for (int i = 0; i < 4; i++) byte(0); add_fix(f, at, at + 4, true); return true; }
            Frag& g = end_frag(Frag::Jump);
            g.val = v;
            g.op = kind == JMP ? 0xEB : 0x70 | cc;
            g.mode = (uint8_t)mode;
            g.is_long = in.disp32;
            next_frag();
            return true;
        }
        if (kind == XBEGIN) { byte(0xC7); byte(0xF8); }
        else byte(kind == CALL ? 0xE8 : op);
        f.size = kind == SHORT ? 1 : near;
        const uint32_t at = pos();
        for (int i = 0; i < f.size; i++) byte(0);
        add_fix(f, at, at + f.size, kind == CALL);
        return true;
    }

    // ---- the variable part of a fragment ----
    Frag& end_frag(Frag::Kind k) {
        Seg& s = cur();
        Frag& f = s.frags.back();
        f.len = (uint32_t)s.data.size() - f.start;
        f.kind = k;
        f.line = line;
        f.text = place_text();
        return f;
    }
    void next_frag() {
        Seg& s = cur();
        s.frags.emplace_back();
        s.frags.back().start = (uint32_t)s.data.size();
    }
    bool is_code() { return sections[cur().section].flags & SHF_X; }
    void add_align(uint64_t to, int64_t fill, int unit, uint64_t max, bool explicit_fill) {
        Section& sec = sections[cur().section];
        if (to > sec.align) sec.align = to;
        if (to <= 1) return;
        Frag& f = end_frag(Frag::Align);
        f.to = to;
        f.max = max;
        f.unit = (uint8_t)unit;
        f.nops = is_code() && (!explicit_fill || (fill == 0x90 && unit == 1));
        f.lead = cur().after_data; // one nop of its own after data, whose last bytes could be a prefix
        f.fill = explicit_fill ? fill : 0;
        f.mode = (uint8_t)mode;
        if (f.nops) cur().after_data = false;
        next_frag(); // f is gone after this
    }

    // ---- sections ----
    static void section_defaults(std::string_view n, uint32_t& flags, uint32_t& type) {
        static const struct { const char* n; uint32_t f, t; bool exact = false; } K[] = {{".text", SHF_A | SHF_X, SHT_PROGBITS}, {".data", SHF_A | SHF_W, SHT_PROGBITS}, {".data1", SHF_A | SHF_W, SHT_PROGBITS, true}, {".bss", SHF_A | SHF_W, SHT_NOBITS}, {".rodata", SHF_A, SHT_PROGBITS}, {".rodata1", SHF_A, SHT_PROGBITS, true},
            {".init", SHF_A | SHF_X, SHT_PROGBITS, true}, {".fini", SHF_A | SHF_X, SHT_PROGBITS, true}, {".init_array", SHF_A | SHF_W, SHT_INIT_ARRAY}, {".fini_array", SHF_A | SHF_W, SHT_FINI_ARRAY}, {".preinit_array", SHF_A | SHF_W, SHT_PREINIT_ARRAY},
            {".tdata", SHF_A | SHF_W | SHF_T, SHT_PROGBITS}, {".tbss", SHF_A | SHF_W | SHF_T, SHT_NOBITS}, {".note", 0, SHT_NOTE}, {".eh_frame", SHF_A, SHT_PROGBITS, true}};
        flags = 0;
        type = SHT_PROGBITS;
        if (n == ".note.GNU-stack") return;
        for (const auto& k : K) { // `.text' and `.text.unlikely', but not `.init.data'
            const size_t l = strlen(k.n);
            if (n.substr(0, l) == k.n && (n.size() == l || (n[l] == '.' && !k.exact))) { flags = k.f; type = k.t; }
        }
    }
    // flags and type of -1 mean the defaults of the name.
    int find_section(std::string_view name, uint32_t flags, uint32_t type, uint64_t entsize, const std::string& group, int unique, bool comdat = false, int link = -1) {
        std::string key(name);
        if (!group.empty() || unique >= 0 || link >= 0) key += '\0' + group + '\0' + std::to_string(unique) + '\0' + std::to_string(link);
        uint32_t df, dt;
        section_defaults(name, df, dt);
        if (flags != ~0u && !(flags & ~df)) flags |= df; // sections with a well-known name have at least its flags
        auto it = section_ids.find(key);
        if (it != section_ids.end()) {
            Section& s = sections[it->second];
            if (flags != ~0u && (flags & ~SHF_G) != (s.flags & ~(uint64_t)SHF_G)) {
                warn("section `" + s.name + "' gets attributes it didn't have before");
                s.flags |= flags;
            }
            if (type != ~0u && type != s.type) { if (s.type == SHT_NOBITS || type == SHT_NOBITS) fail("section `" + s.name + "' had another type before"); }
            return it->second;
        }
        sections.emplace_back();
        Section& s = sections.back();
        s.name = std::string(name);
        s.flags = flags == ~0u ? df : flags;
        s.type = type == ~0u ? dt : type;
        s.entsize = !entsize && s.type >= SHT_INIT_ARRAY && s.type <= SHT_PREINIT_ARRAY ? 8 : entsize;
        s.group = group;
        s.comdat = comdat;
        s.unique = unique;
        s.link = link;
        section_ids.emplace(key, (int)sections.size() - 1);
        return (int)sections.size() - 1;
    }
    void enter(int section, int number) {
        Section& s = sections[section];
        for (int g : s.segs) if (segs[g].number == number) { prev_seg = seg; seg = g; return; }
        segs.emplace_back();
        segs.back().section = section;
        segs.back().number = number;
        s.segs.push_back((int)segs.size() - 1);
        prev_seg = seg;
        seg = (int)segs.size() - 1;
    }
    bool section_directive(std::string_view rest, bool push) {
        auto parts = split(rest);
        if (parts.empty()) return fail("missing section name");
        std::string name(parts[0]);
        if (name[0] == '"') { Scan k{parts[0]}; if (!read_string(k, name)) return false; if (k.peek()) return fail("bad section name"); }
        size_t i = 1;
        int64_t number = 0;
        if (push && parts.size() > 1 && parts[1][0] != '"' && parts[1][0] != '@' && parts[1][0] != '%') { if (!parse_const(parts[1], number)) return false; i = 2; }
        uint32_t flags = ~0u, type = ~0u;
        uint64_t entsize = 0;
        std::string group;
        bool comdat = false, same_group = false;
        int unique = -1, link = -1;
        if (i < parts.size() && !parts[i].empty() && parts[i][0] == '"') {
            Scan k{parts[i++]};
            std::string f;
            if (!read_string(k, f)) return false;
            flags = 0;
            for (char c : f) {
                switch (c) {
                    case 'a': flags |= SHF_A; break; case 'w': flags |= SHF_W; break; case 'x': flags |= SHF_X; break; case 'M': flags |= SHF_M; break; case 'S': flags |= SHF_S; break; case 'G': flags |= SHF_G; break;
                    case 'T': flags |= SHF_T; break; case 'o': flags |= SHF_LINK_ORDER; break; case 'R': flags |= SHF_RETAIN; break; case 'e': flags |= SHF_E; break; case '?': same_group = true; break;
                    default: return fail(std::string("unknown section flag `") + c + "'");
                }
            }
        }
        if (i < parts.size() && !parts[i].empty() && (parts[i][0] == '@' || parts[i][0] == '%' || parts[i][0] == '"')) {
            std::string t(parts[i++].substr(1));
            if (!t.empty() && t.back() == '"') t.pop_back();
            static const struct { const char* n; uint32_t t; } T[] = {{"progbits", SHT_PROGBITS}, {"nobits", SHT_NOBITS}, {"note", SHT_NOTE}, {"init_array", SHT_INIT_ARRAY}, {"fini_array", SHT_FINI_ARRAY}, {"preinit_array", SHT_PREINIT_ARRAY}, {"unwind", SHT_X86_64_UNWIND}};
            for (const auto& x : T) if (t == x.n) type = x.t;
            if (type == ~0u) { int64_t v; if (t.empty() || !digit(t[0]) || !parse_const(t, v)) return fail("unknown section type `" + t + "'"); type = (uint32_t)v; }
        }
        if (flags != ~0u && (flags & SHF_M)) {
            int64_t e = 0;
            if (i >= parts.size() || !parse_const(parts[i++], e) || e <= 0) return fail("a mergeable section needs its entry size");
            entsize = (uint64_t)e;
        }
        if (flags != ~0u && (flags & SHF_LINK_ORDER)) {
            if (i >= parts.size()) return fail("section flag `o' needs a symbol");
            Scan k{parts[i++]};
            std::string n;
            if (!read_name(k, n)) return fail("section flag `o' needs a symbol");
            link = symbol(n);
        }
        if (flags != ~0u && (flags & SHF_G)) {
            if (i >= parts.size()) return fail("section flag `G' needs a group name");
            Scan k{parts[i++]};
            if (!read_name(k, group)) return fail("section flag `G' needs a group name");
            if (i < parts.size() && parts[i] == "comdat") { comdat = true; i++; }
        }
        if (same_group && !sections[cur().section].group.empty()) { group = sections[cur().section].group; comdat = sections[cur().section].comdat; flags |= SHF_G; }
        if (i + 1 < parts.size() && parts[i] == "unique") { int64_t u; if (!parse_const(parts[i + 1], u)) return false; unique = (int)u; i += 2; }
        if (i < parts.size()) return fail("unexpected `" + std::string(parts[i]) + "'");
        const std::pair<int, int> was{seg, prev_seg};
        const int s = find_section(name, flags, type, entsize, group, unique, comdat, link);
        if (!error.empty()) return false;
        enter(s, (int)number);
        if (push) stack.push_back(was);
        return true;
    }

    // ---- data ----
    bool may_have_data() {
        cur().after_data = true; // zeros are fine in .bss, and relocate() finds anything else
        return true;
    }
    void put(uint64_t v, int size) { for (int i = 0; i < size; i++) byte((uint8_t)(i < 8 ? v >> (8 * i) : 0)); }
    bool value(const Val& v, int size) {
        int64_t c;
        if (constant(v, c)) {
            if (size < 8 && (c < -(int64_t(1) << (8 * size)) || c >= int64_t(1) << (8 * size))) warn("value of `" + cur_text.substr(0, 60) + "' truncated to " + std::to_string(size) + " bytes");
            put((uint64_t)c, size);
            return true;
        }
        Fix f;
        f.size = (uint8_t)size;
        f.val = v;
        const uint32_t at = pos();
        put(0, size);
        add_fix(f, at, at);
        return true;
    }
    bool values(std::string_view rest, int size) {
        if (!may_have_data()) return false;
        for (const auto& p : split(rest)) {
            Val v;
            if (!parse_value(p, v) || !value(v, size)) return false;
        }
        return true;
    }
    bool octa(std::string_view rest) {
        if (!may_have_data()) return false;
        for (const auto& p : split(rest)) {
            if (p.size() > 2 && p[0] == '0' && (p[1] | 32) == 'x') {
                unsigned __int128 n = 0;
                if (p.size() > 34) return fail("the number doesn't fit in 128 bits");
                for (char c : p.substr(2)) { if (!isxdigit((unsigned char)c)) return fail("bad number"); n = n << 4 | (unsigned)(digit(c) ? c - '0' : (c | 32) - 'a' + 10); }
                put((uint64_t)n, 8);
                put((uint64_t)(n >> 64), 8);
            } else {
                int64_t c;
                if (!parse_const(p, c)) return false;
                put((uint64_t)c, 8);
                put(c < 0 ? ~0ull : 0, 8);
            }
        }
        return true;
    }
    bool floats(std::string_view rest, char kind) {
        if (!may_have_data()) return false;
        for (const auto& p : split(rest)) {
            std::string t(p);
            if (t.size() > 2 && t[0] == '0' && (t[1] == 'f' || t[1] == 'd' || t[1] == 'e' || t[1] == 'r')) t = t.substr(2); // 0f1.5
            char* e = nullptr;
            const char* b = t.c_str();
            if (kind == 'f') { const float x = strtof(b, &e); bytes((const uint8_t*)&x, 4); }
            else if (kind == 'd') { const double x = strtod(b, &e); bytes((const uint8_t*)&x, 8); }
            else { const long double x = strtold(b, &e); bytes((const uint8_t*)&x, 10); }
            if (t.empty() || *e) return fail("bad floating-point number `" + std::string(p) + "'");
        }
        return true;
    }
    bool strings(std::string_view rest, bool zero, int width) {
        if (!may_have_data()) return false;
        for (const auto& p : split(rest)) {
            Scan k{p};
            std::string s;
            if (mark_strings && width == 1) {
                Scan c{p};
                if (!read_string(c, s)) return false;
                const int m = symbol(STRING_MARK + std::to_string(symbols.size()));
                place(m);
                symbols[m].size.c = (int64_t)s.size() + (zero ? 1 : 0);
                symbols[m].has_size = !c.peek(); // not for several strings in a row
                s.clear();
            }
            do {
                if (!read_string(k, s)) return false;
                for (char c : s) { byte((uint8_t)c); for (int i = 1; i < width; i++) byte(0); }
            } while (k.peek());
            if (zero) for (int i = 0; i < width; i++) byte(0);
        }
        return true;
    }
    bool base64(std::string_view rest) {
        if (!may_have_data()) return false;
        for (const auto& p : split(rest)) {
            Scan k{p};
            std::string s;
            if (!read_string(k, s) || k.peek()) return fail("bad `.base64'");
            uint32_t v = 0;
            int bits = 0;
            size_t i = 0;
            for (; i < s.size() && s[i] != '='; i++) {
                const char c = s[i];
                const int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : digit(c) ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
                if (d < 0) return fail("bad `.base64'");
                v = v << 6 | (uint32_t)d;
                if ((bits += 6) >= 8) { bits -= 8; byte((uint8_t)(v >> bits)); }
            }
            if (s.size() % 4 || s.size() - i > 2 || s.find_first_not_of('=', i) != std::string::npos) return fail("bad `.base64'");
        }
        return true;
    }
    bool skip(std::string_view count, std::string_view fill, int unit) {
        Val n;
        int64_t f = 0, c;
        if (!parse_value(count, n) || (!fill.empty() && !parse_const(fill, f))) return false;
        if (sections[cur().section].type != SHT_NOBITS) cur().after_data = true;
        else if (f) return fail("data in section `" + sections[cur().section].name + "', which has none");
        if (constant(n, c)) {
            if (c < 0) return fail("negative size");
            if ((uint64_t)c * (uint64_t)unit < 4096) { for (int64_t i = 0; i < c; i++) fill_unit(f, unit); return true; }
        }
        Frag& g = end_frag(Frag::Space);
        g.val = n;
        g.fill = f;
        g.unit = (uint8_t)unit;
        next_frag();
        return true;
    }
    void fill_unit(int64_t f, int unit) { for (int i = 0; i < unit; i++) byte(i < 8 ? (uint8_t)(f >> (8 * i)) : 0); }

    bool read_file(std::string_view arg, std::string& name, std::string& out, std::string_view& rest) {
        Scan k{arg};
        if (!read_string(k, name)) return false;
        rest = trim(arg.substr(k.p));
        std::vector<std::string> dirs{std::string()};
        const std::string f = current_file();
        if (f.rfind('/') != std::string::npos) dirs.push_back(f.substr(0, f.rfind('/')));
        dirs.insert(dirs.end(), include_dirs.begin(), include_dirs.end());
        for (const auto& d : dirs) {
            if (!d.empty() && name[0] == '/') break;
            FILE* fp = fopen((d.empty() ? name : d + "/" + name).c_str(), "rb");
            if (!fp) continue;
            char buf[65536];
            size_t n;
            out.clear();
            while ((n = fread(buf, 1, sizeof buf, fp)) > 0) out.append(buf, n);
            const bool ok = !ferror(fp);
            fclose(fp);
            if (ok) return true;
        }
        return fail("can't read file `" + name + "'");
    }

    // ---- directives ----
    template <class F> bool each_symbol(std::string_view rest, F f) {
        for (const auto& p : split(rest)) {
            Scan k{p};
            std::string n;
            if (!read_name(k, n) || k.peek()) return fail("expected a symbol");
            f(symbols[symbol(n)]);
        }
        return true;
    }

    bool directive(const std::string& d, std::string_view rest) {
        // Most frequent first
        static const std::unordered_map<std::string_view, int> ids = {
            {".byte", 1}, {".dc.b", 1}, {".word", 2}, {".short", 2}, {".hword", 2}, {".2byte", 2}, {".value", 2}, {".dc.w", 2}, {".long", 4}, {".int", 4}, {".4byte", 4}, {".dc.l", 4}, {".quad", 8}, {".8byte", 8}, {".dc.a", 8}, {".octa", 16},
            {".set", 20}, {".equ", 20}, {".equiv", 21}, {".globl", 22}, {".global", 22}, {".weak", 23}, {".local", 24}, {".hidden", 25}, {".protected", 26}, {".internal", 27}, {".type", 28}, {".size", 29},
            {".section", 30}, {".pushsection", 31}, {".popsection", 32}, {".previous", 33}, {".subsection", 34}, {".text", 35}, {".data", 36}, {".bss", 37},
            {".align", 40}, {".balign", 40}, {".balignw", 41}, {".balignl", 42}, {".p2align", 43}, {".p2alignw", 44}, {".p2alignl", 45}, {".skip", 46}, {".space", 46}, {".zero", 46}, {".fill", 47}, {".org", 48}, {".nops", 49},
            {".ascii", 50}, {".asciz", 51}, {".string", 51}, {".string8", 51}, {".string16", 52}, {".string32", 53}, {".float", 54}, {".single", 54}, {".dc.s", 54}, {".double", 55}, {".dc.d", 55}, {".tfloat", 56}, {".uleb128", 57}, {".sleb128", 58}, {".incbin", 59}, {".base64", 90},
            {".macro", 60}, {".rept", 61}, {".irp", 61}, {".irpc", 61}, {".exitm", 62}, {".purgem", 63}, {".include", 64}, {".error", 65}, {".err", 65}, {".warning", 66}, {".print", 67}, {".end", 68}, {".abort", 65},
            {".code64", 70}, {".code32", 71}, {".code16", 72}, {".att_syntax", 73}, {".arch", 74}, {".noaltmacro", 74}, {".list", 74}, {".nolist", 74}, {".title", 74}, {".sbttl", 74}, {".eject", 74}, {".psize", 74}, {".version", 74},
            {".comm", 80}, {".common", 80}, {".lcomm", 81}, {".ident", 82}, {".file", 83}, {".symver", 84}, {".extern", 85}, {".reloc", 87}, {".endm", 86}, {".endr", 86}};
        const auto it = ids.find(d);
        if (it == ids.end()) {
            if (d.substr(0, 5) == ".cfi_") return cfi(d, rest);
            return fail("directive `" + d + "' is not supported");
        }
        const int id = it->second;
        const bool code_dir = id >= 30 && id < 40;
        switch (id) {
            case 1: case 2: case 4: case 8: return values(rest, id);
            case 16: return octa(rest);
            case 20: case 21: {
                const auto p = split_first(rest);
                if (trim(p.second).empty()) return fail("`" + d + "' needs a value");
                return set_symbol(p.first, p.second, id == 21);
            }
            case 22: return each_symbol(rest, [](Symbol& s) { if (s.bind != STB_WEAK) s.bind = STB_GLOBAL; s.explicit_bind = true; });
            case 23: return each_symbol(rest, [](Symbol& s) { s.bind = STB_WEAK; s.explicit_bind = true; });
            case 24: return each_symbol(rest, [](Symbol& s) { s.bind = STB_LOCAL; s.explicit_bind = false; s.local = true; });
            case 25: return each_symbol(rest, [](Symbol& s) { s.vis = 2; });
            case 26: return each_symbol(rest, [](Symbol& s) { s.vis = 3; });
            case 27: return each_symbol(rest, [](Symbol& s) { s.vis = 1; });
            case 28: {
                Scan k{rest};
                std::string n, t;
                if (!read_name(k, n)) return fail("expected a symbol");
                if (k.peek() == ',') k.p++;
                const char c = k.peek();
                if (c == '@' || c == '%' || c == '#') k.p++;
                if (!read_name(k, t) || k.peek()) return fail("bad `.type'");
                static const struct { const char* n; uint8_t t; } T[] = {{"function", STT_FUNC}, {"STT_FUNC", STT_FUNC}, {"object", STT_OBJECT}, {"STT_OBJECT", STT_OBJECT}, {"notype", STT_NOTYPE}, {"STT_NOTYPE", STT_NOTYPE}, {"tls_object", STT_TLS}, {"STT_TLS", STT_TLS},
                    {"common", STT_OBJECT}, {"STT_COMMON", STT_OBJECT}, {"gnu_indirect_function", STT_GNU_IFUNC}, {"STT_GNU_IFUNC", STT_GNU_IFUNC}, {"gnu_unique_object", STT_OBJECT}};
                for (const auto& x : T) if (t == x.n) {
                    Symbol& s = symbols[symbol(n)];
                    s.type = x.t;
                    if (t == "gnu_unique_object") s.bind = STB_GNU_UNIQUE;
                    return true;
                }
                return fail("unknown symbol type `" + t + "'");
            }
            case 29: {
                Scan k{rest};
                std::string n;
                if (!read_name(k, n) || k.peek() != ',') return fail("bad `.size'");
                Val v;
                if (!parse_value(rest.substr(k.p + 1), v)) return false;
                Symbol& s = symbols[symbol(n)];
                s.size = v;
                s.has_size = true;
                return true;
            }
            case 30: return section_directive(rest, false);
            case 31: return section_directive(rest, true);
            case 32:
                if (stack.empty()) return fail("`.popsection' without `.pushsection'");
                seg = stack.back().first;
                prev_seg = stack.back().second;
                stack.pop_back();
                return true;
            case 33:
                if (prev_seg < 0) return fail("`.previous' without a section before this one");
                std::swap(seg, prev_seg);
                return true;
            case 34: case 35: case 36: case 37: {
                int64_t n = 0;
                if (!rest.empty() && !parse_const(rest, n)) return false;
                enter(id == 34 ? cur().section : find_section(id == 35 ? ".text" : id == 36 ? ".data" : ".bss", ~0u, ~0u, 0, {}, -1), (int)n);
                return true;
            }
            case 40: case 41: case 42: case 43: case 44: case 45: {
                const auto p = split(rest);
                int64_t to = 0, fill = 0, max = 0;
                if (p.size() > 3) return fail("too many operands");
                if (!p.empty() && !p[0].empty() && !parse_const(p[0], to)) return false;
                if (p.size() > 1 && !p[1].empty() && !parse_const(p[1], fill)) return false;
                if (p.size() > 2 && !p[2].empty() && !parse_const(p[2], max)) return false;
                if (id >= 43) { if (to < 0 || to > 31) return fail("alignment out of range"); to = int64_t(1) << to; }
                if (to < 0 || (to & (to - 1)) || max < 0) return fail("the alignment has to be a power of 2");
                const bool given = p.size() > 1 && !p[1].empty();
                if (given && fill && sections[cur().section].type == SHT_NOBITS) return fail("data in section `" + sections[cur().section].name + "', which has none");
                add_align((uint64_t)to, fill, id == 40 || id == 43 ? 1 : id == 41 || id == 44 ? 2 : 4, (uint64_t)max, given);
                return true;
            }
            case 46: {
                const auto p = split(rest);
                if (p.empty() || p.size() > 2) return fail("bad `" + d + "'");
                return skip(p[0], p.size() > 1 ? p[1] : std::string_view(), 1);
            }
            case 47: {
                const auto p = split(rest);
                int64_t size = 1;
                if (p.empty() || p.size() > 3) return fail("bad `.fill'");
                if (p.size() > 1 && !p[1].empty() && !parse_const(p[1], size)) return false;
                if (size < 0 || size > 8) return fail("the size of `.fill' has to be 0 to 8");
                int64_t v = 0;
                if (p.size() > 2 && !p[2].empty() && !parse_const(p[2], v)) return false;
                return size == 0 || skip(p[0], std::to_string((uint32_t)v), (int)size); // only 4 bytes of the value count
            }
            case 48: {
                const auto p = split(rest);
                Val v;
                int64_t f = 0;
                if (p.empty() || p.size() > 2 || !parse_value(p[0], v) || (p.size() > 1 && !parse_const(p[1], f))) return fail("bad `.org'");
                Frag& g = end_frag(Frag::Org);
                g.val = v;
                g.fill = f;
                next_frag();
                return true;
            }
            case 49: {
                int64_t n;
                if (!parse_const(rest, n)) return false;
                if (n < 0 || n > 1 << 20 || mode == 16) return fail("bad `.nops'");
                std::vector<uint8_t> b;
                put_nops(b, (uint32_t)n, false);
                bytes(b.data(), b.size());
                return true;
            }
            case 90: return base64(rest);
            case 50: return strings(rest, false, 1);
            case 51: return strings(rest, true, 1);
            case 52: return strings(rest, true, 2);
            case 53: return strings(rest, true, 4);
            case 54: return floats(rest, 'f');
            case 55: return floats(rest, 'd');
            case 56: return floats(rest, 't');
            case 57: case 58:
                if (!may_have_data()) return false;
                for (const auto& p : split(rest)) {
                    Val v;
                    int64_t c;
                    if (!parse_value(p, v)) return false;
                    if (constant(v, c)) { std::vector<uint8_t> b; leb(b, c, id == 58); bytes(b.data(), b.size()); continue; }
                    Frag& g = end_frag(Frag::Leb);
                    g.val = v;
                    g.sign = id == 58;
                    next_frag();
                }
                return true;
            case 59: {
                std::string n, data;
                std::string_view r;
                int64_t skip_n = 0, count = -1;
                if (!may_have_data() || !read_file(rest, n, data, r)) return false;
                if (!r.empty()) {
                    const auto p = split(r.substr(r[0] == ','));
                    if (p.size() > 2 || (!p.empty() && !p[0].empty() && !parse_const(p[0], skip_n)) || (p.size() > 1 && !parse_const(p[1], count))) return fail("bad `.incbin'");
                }
                if (skip_n < 0 || (uint64_t)skip_n > data.size() || (count >= 0 && (uint64_t)(skip_n + count) > data.size())) return fail("`.incbin' reads past the end of `" + n + "'");
                bytes((const uint8_t*)data.data() + skip_n, count < 0 ? data.size() - (size_t)skip_n : (size_t)count);
                return true;
            }
            case 60: return define_macro(rest);
            case 61: return repeat(d, rest);
            case 62: {
                while (!inputs.empty() && !inputs.back().macro) return fail("`.exitm' outside of a macro");
                cond.resize(inputs.back().conds);
                inputs.back().pos = inputs.back().text.size();
                return true;
            }
            case 63: return each_name(rest, [&](const std::string& n) { return macros.erase(lower(n)) || fail("there is no macro `" + n + "'"); });
            case 64: {
                std::string n, text, clean;
                std::string_view r;
                if (!read_file(rest, n, text, r)) return false;
                if (inputs.size() > 200) return fail("files are nested too deeply");
                if (!strip_comments(text, clean)) return false;
                push_input(std::move(clean), n, 1);
                return true;
            }
            case 65: {
                Scan k{rest};
                std::string m;
                if (k.peek() == '"') read_string(k, m);
                return fail(m.empty() ? "`" + d + "'" : m);
            }
            case 66: { Scan k{rest}; std::string m; if (k.peek() == '"' && !read_string(k, m)) return false; warn(m); return true; }
            case 67: return true;
            case 68: ended = true; return true;
            case 70: mode = 64; return true;
            case 71: mode = 32; return true;
            case 72: mode = 16; return true;
            case 73: return rest.empty() || rest == "prefix" || fail("`.att_syntax " + std::string(rest) + "' is not supported");
            case 74: return true; // about listings, or what is the case already
            case 80: case 81: {
                const auto p = split(rest);
                int64_t size = 0, al = 0;
                if (p.size() < 2 || p.size() > 3 || !parse_const(p[1], size) || size < 0 || (p.size() > 2 && !parse_const(p[2], al))) return fail("bad `" + d + "'");
                Scan k{p[0]};
                std::string n;
                if (!read_name(k, n)) return fail("expected a symbol");
                const int i = symbol(n);
                if (al < 0 || (al & (al - 1))) return fail("the alignment has to be a power of 2");
                if (!al) { al = 1; while (id == 81 ? al < 8 && al * 2 <= size : al < 16 && al < size) al <<= 1; } // .lcomm rounds down, .comm up
                Symbol& s = symbols[i];
                if (s.def != Symbol::Undefined && !(s.def == Symbol::Common && id == 80)) return fail("symbol `" + n + "' is already defined");
                s.has_size = true;
                s.type = STT_OBJECT;
                s.align = (uint64_t)al;
                s.size = Val{};
                s.size.c = size;
                if (id == 81 || s.local) { s.bind = STB_LOCAL; return place_common(i); }
                s.def = Symbol::Common; // moved to .bss at the end if it is local
                locals_known.push_back(i);
                return true;
            }
            case 82: {
                Scan k{rest};
                std::string t;
                if (!read_string(k, t)) return false;
                const int was = seg, was_prev = prev_seg;
                const int s = find_section(".comment", SHF_M | SHF_S, SHT_PROGBITS, 1, {}, -1);
                enter(s, 0);
                if (cur().data.empty()) byte(0);
                bytes((const uint8_t*)t.c_str(), t.size() + 1);
                seg = was;
                prev_seg = was_prev;
                return true;
            }
            case 83: {
                Scan k{rest};
                std::string n;
                if (k.peek() != '"') return fail("line numbers for debuggers (`.file' with a number) are not supported");
                if (!read_string(k, n)) return false;
                files.push_back(n);
                return true;
            }
            case 84: {
                const auto p = split_first(rest);
                const std::string n(trim(p.first)), v(trim(p.second));
                const size_t at = v.find('@');
                if (n.empty() || at == std::string::npos) return fail("bad `.symver'");
                symvers.emplace_back(symbol(n), v);
                return true;
            }
            case 87: { // .reloc ., type, symbol + n
                const auto p = split(rest);
                Fix f;
                for (uint32_t t = 1; p.size() == 3 && t < 64; t++) if (const char* n = reloc_name(t)) if (p[1] == n) f.raw = (uint8_t)t;
                if (!f.raw || p[0] != ".") return fail("`.reloc' is only supported as `.reloc ., type, symbol+n'");
                if (!parse_value(p[2], f.val)) return false;
                add_fix(f, pos(), pos());
                return true;
            }
            case 85: return true; // every undefined symbol is external
            case 86: return fail("`" + d + "' without its beginning");
        }
        (void)code_dir;
        return fail("directive `" + d + "' is not supported");
    }
    template <class F> bool each_name(std::string_view rest, F f) {
        for (const auto& p : split(rest)) if (!f(std::string(trim(p)))) return false;
        return true;
    }
    std::vector<int> locals_known;                        // .comm symbols
    std::vector<std::pair<int, std::string>> symvers;

    bool place_common(int i) { // into .bss
        const int was = seg, was_prev = prev_seg;
        enter(find_section(".bss", SHF_A | SHF_W, SHT_NOBITS, 0, {}, -1), 0);
        add_align(symbols[i].align, 0, 1, 0, true);
        symbols[i].def = Symbol::Undefined;
        place(i);
        const int64_t n = symbols[i].size.c;
        Frag& g = end_frag(Frag::Space);
        g.val.c = n;
        next_frag();
        seg = was;
        prev_seg = was_prev;
        return true;
    }

    // ---- unwind tables ----
    struct CfaOp { uint8_t op; int64_t a = 0, b = 0; int sym = -1; std::vector<uint8_t> raw; bool operator==(const CfaOp& o) const { return op == o.op && a == o.a && b == o.b && raw == o.raw; } };
    enum : uint8_t { CFA_ADVANCE = 0x40, CFA_OFFSET = 0x80, CFA_RESTORE = 0xC0, CFA_DEF = 0x0C, CFA_DEF_REG = 0x0D, CFA_DEF_OFF = 0x0E, CFA_UNDEFINED = 7, CFA_SAME = 8, CFA_REGISTER = 9, CFA_REMEMBER = 0x0A, CFA_RESTORE_STATE = 0x0B, CFA_VAL_OFFSET = 0x14, CFA_ESCAPE = 0xFF };
    struct Fde {
        int start = -1, end = -1, section_seg = -1, last = -1;
        std::vector<CfaOp> ops;
        bool    signal = false;
        uint8_t per_enc = 0xFF, lsda_enc = 0xFF;
        Val     per, lsda;
        std::string per_text;
        int     ra = 16;
        int64_t cfa = 8;
        std::vector<int64_t> saved;
    };
    std::deque<Fde> fdes;
    Fde*            fde = nullptr;
    bool            want_eh = true, want_debug = false;

    bool cfi_register(std::string_view s, int64_t& n) {
        s = trim(s);
        const Reg r = reg_token(s);
        if (!r.cls) { if (!s.empty() && s[0] == '%') return fail("bad register `" + std::string(s) + "'"); return parse_const(s, n); }
        static const uint8_t Q[] = {0, 2, 1, 3, 7, 6, 4, 5};
        if (r.cls == RC_Q) n = r.num < 8 ? Q[r.num] : r.num;
        else if (r.cls == RC_IP) n = 16;
        else if (r.cls == RC_X) n = r.num < 16 ? 17 + r.num : 67 + r.num - 16;
        else if (r.cls == RC_ST) n = 33 + r.num;
        else if (r.cls == RC_MMX) n = 41 + r.num;
        else return fail("register `" + std::string(s) + "' has no number for unwinding");
        return true;
    }
    bool cfi(const std::string& d, std::string_view rest) {
        const auto p = split(rest);
        if (d == ".cfi_sections") {
            want_eh = want_debug = false;
            for (const auto& s : p) { if (s == ".eh_frame") want_eh = true; else if (s == ".debug_frame") want_debug = true; else return fail("`.cfi_sections " + std::string(s) + "' is not supported"); }
            return true;
        }
        if (d == ".cfi_startproc") {
            if (fde) return fail("`.cfi_startproc' inside of another one");
            fdes.emplace_back();
            fde = &fdes.back();
            fde->start = fde->last = here();
            fde->section_seg = seg;
            if (rest == "simple") fde->cfa = 0;
            else if (!rest.empty()) return fail("bad `.cfi_startproc'");
            else { CfaOp a{CFA_DEF, 7, 8}, b{CFA_OFFSET, 16, -8}; fde->ops.push_back(a); fde->ops.push_back(b); }
            return true;
        }
        if (!fde) return fail("`" + d + "' without `.cfi_startproc'");
        if (d == ".cfi_endproc") { fde->end = here(); if (segs[fde->section_seg].section != cur().section) return fail("`.cfi_endproc' in another section than its beginning"); fde = nullptr; return true; }
        if (d == ".cfi_signal_frame") { fde->signal = true; return true; }
        if (d == ".cfi_return_column") { int64_t n; if (!cfi_register(rest, n)) return false; fde->ra = (int)n; return true; }
        if (d == ".cfi_personality" || d == ".cfi_lsda") {
            int64_t e;
            if (p.empty() || !parse_const(p[0], e)) return fail("bad `" + d + "'");
            const bool per = d == ".cfi_personality";
            if (e != 0xFF) {
                const int size = (e & 7) == 0 || (e & 7) == 4 ? 8 : (e & 7) == 3 ? 4 : 0;
                if (p.size() != 2 || !size || (e & 0x70 && (e & 0x70) != 0x10)) return fail("bad `" + d + "'");
                if (!parse_value(p[1], per ? fde->per : fde->lsda)) return false;
                if (per) fde->per_text = std::string(p[1]);
            }
            (per ? fde->per_enc : fde->lsda_enc) = (uint8_t)e;
            return true;
        }
        CfaOp o{};
        int64_t a = 0, b = 0;
        auto regs = [&](bool second) { return p.size() == (second ? 2u : 1u) ? cfi_register(p[0], a) && (!second || parse_const(p[1], b)) : fail("bad `" + d + "'"); };
        auto off = [&] { return p.size() == 1 ? parse_const(p[0], a) : fail("bad `" + d + "'"); };
        if (d == ".cfi_def_cfa") { if (!regs(true)) return false; o = {CFA_DEF, a, b}; fde->cfa = b; }
        else if (d == ".cfi_def_cfa_register") { if (!regs(false)) return false; o = {CFA_DEF_REG, a}; }
        else if (d == ".cfi_def_cfa_offset") { if (!off()) return false; o = {CFA_DEF_OFF, a}; fde->cfa = a; }
        else if (d == ".cfi_adjust_cfa_offset") { if (!off()) return false; fde->cfa += a; o = {CFA_DEF_OFF, fde->cfa}; }
        else if (d == ".cfi_offset") { if (!regs(true)) return false; o = {CFA_OFFSET, a, b}; }
        else if (d == ".cfi_rel_offset") { if (!regs(true)) return false; o = {CFA_OFFSET, a, b - fde->cfa}; }
        else if (d == ".cfi_val_offset") { if (!regs(true)) return false; o = {CFA_VAL_OFFSET, a, b}; }
        else if (d == ".cfi_register") { if (p.size() != 2 || !cfi_register(p[0], a) || !cfi_register(p[1], b)) return fail("bad `.cfi_register'"); o = {CFA_REGISTER, a, b}; }
        else if (d == ".cfi_restore" || d == ".cfi_undefined" || d == ".cfi_same_value") {
            if (p.empty()) return fail("bad `" + d + "'");
            for (size_t i = 0; i < p.size(); i++) {
                if (!cfi_register(p[i], a)) return false;
                o = {d == ".cfi_restore" ? (uint8_t)CFA_RESTORE : d == ".cfi_undefined" ? (uint8_t)CFA_UNDEFINED : (uint8_t)CFA_SAME, a};
                if (i + 1 < p.size()) add_cfa(o);
            }
        }
        else if (d == ".cfi_remember_state") { o = {CFA_REMEMBER}; fde->saved.push_back(fde->cfa); }
        else if (d == ".cfi_restore_state") { if (fde->saved.empty()) return fail("`.cfi_restore_state' without `.cfi_remember_state'"); o = {CFA_RESTORE_STATE}; fde->cfa = fde->saved.back(); fde->saved.pop_back(); }
        else if (d == ".cfi_escape") { o = {CFA_ESCAPE}; for (const auto& s : p) { if (!parse_const(s, a)) return false; o.raw.push_back((uint8_t)a); } }
        else return fail("directive `" + d + "' is not supported");
        add_cfa(o);
        return true;
    }
    void add_cfa(CfaOp o) {
        const int now = here();
        Val v;
        int64_t c = 1;
        v.sym = now;
        v.sub = fde->last;
        if (!(constant(v, c) && c == 0)) { CfaOp adv{CFA_ADVANCE}; adv.sym = now; adv.a = (int64_t)fde->last; fde->ops.push_back(adv); fde->last = now; }
        fde->ops.push_back(std::move(o));
    }
    static void leb(std::vector<uint8_t>& out, int64_t v, bool sign) {
        for (;;) {
            const uint8_t b = v & 0x7F;
            v = sign ? v >> 7 : (int64_t)((uint64_t)v >> 7);
            if (sign ? (v == 0 && !(b & 0x40)) || (v == -1 && (b & 0x40)) : v == 0) { out.push_back(b); return; }
            out.push_back(b | 0x80);
        }
    }
    void uleb(int64_t v) { std::vector<uint8_t> b; leb(b, v, false); bytes(b.data(), b.size()); }
    void sleb(int64_t v) { std::vector<uint8_t> b; leb(b, v, true); bytes(b.data(), b.size()); }

    bool put_cfa(const CfaOp& o) {
        switch (o.op) {
            case CFA_ADVANCE: {
                Val v;
                int64_t c;
                v.sym = o.sym;
                v.sub = (int32_t)o.a;
                if (constant(v, c)) { put_advance(cur().data, c); return true; }
                Frag& g = end_frag(Frag::Advance);
                g.val = v;
                next_frag();
                return true;
            }
            case CFA_DEF: if (o.b < 0) return fail_at("", "negative offset in `.cfi_def_cfa'"); byte(o.op); uleb(o.a); uleb(o.b); return true;
            case CFA_DEF_OFF: if (o.a < 0) return fail_at("", "negative offset in `.cfi_def_cfa_offset'"); byte(o.op); uleb(o.a); return true;
            case CFA_DEF_REG: case CFA_UNDEFINED: case CFA_SAME: byte(o.op); uleb(o.a); return true;
            case CFA_REGISTER: byte(o.op); uleb(o.a); uleb(o.b); return true;
            case CFA_OFFSET:
                if (o.b % 8) return fail_at("", "an offset for unwinding has to be a multiple of 8");
                if (o.b > 0) { byte(0x11); uleb(o.a); sleb(o.b / -8); }
                else if (o.a < 64) { byte(CFA_OFFSET | (uint8_t)o.a); uleb(o.b / -8); }
                else { byte(5); uleb(o.a); uleb(o.b / -8); }
                return true;
            case CFA_VAL_OFFSET:
                if (o.b % 8) return fail_at("", "an offset for unwinding has to be a multiple of 8");
                byte(o.b > 0 ? 0x15 : 0x14);
                uleb(o.a);
                if (o.b > 0) sleb(o.b / -8); else uleb(o.b / -8);
                return true;
            case CFA_RESTORE: if (o.a < 64) byte(CFA_RESTORE | (uint8_t)o.a); else { byte(6); uleb(o.a); } return true;
            case CFA_ESCAPE: bytes(o.raw.data(), o.raw.size()); return true;
            default: byte(o.op); return true;
        }
    }
    static void put_advance(std::vector<uint8_t>& d, int64_t n) {
        if (n == 0) return;
        if (n < 0x40) d.push_back(CFA_ADVANCE | (uint8_t)n);
        else {
            const int size = n < 0x100 ? 1 : n < 0x10000 ? 2 : 4;
            d.push_back(size == 1 ? 2 : size == 2 ? 3 : 4);
            for (int i = 0; i < size; i++) d.push_back((uint8_t)(n >> (8 * i)));
        }
    }
    void pointer(const Val& v, int size, bool pcrel) {
        Fix f;
        f.size = (uint8_t)size;
        f.pcrel = pcrel;
        f.sign = true;
        f.val = v;
        const uint32_t at = pos();
        put(0, size);
        add_fix(f, at, at);
    }

    bool finish_cfi() {
        cur_text.clear();
        if (fde) return fail_at("", "`.cfi_startproc' without `.cfi_endproc'");
        if (fdes.empty()) return true;
        if (want_eh) frame_section(true);
        if (want_debug && error.empty()) frame_section(false);
        return error.empty();
    }
    void frame_section(bool eh) {
        enter(find_section(eh ? ".eh_frame" : ".debug_frame", eh ? SHF_A : 0, SHT_PROGBITS, 0, {}, -1), 0);
        sections[cur().section].align = 8;
        struct Cie { int sym; const Fde* from; size_t n; };
        std::vector<Cie> cies;
        const int start_of_section = here();
        for (size_t i = 0; i < fdes.size() && error.empty(); i++) {
            const Fde& f = fdes[i];
            // Whatever comes before the code has moved belongs to the CIE, which functions that begin with it share.
            auto head = [](const Fde& x) { size_t n = 0; while (n < x.ops.size() && x.ops[n].op != CFA_ADVANCE && x.ops[n].op != CFA_REMEMBER && x.ops[n].op != CFA_ESCAPE) n++; return n; };
            const size_t h = head(f);
            const Cie* cie = nullptr;
            for (const Cie& c : cies) {
                const Fde& g = *c.from;
                if (c.n <= f.ops.size() && f.signal == g.signal && f.per_enc == g.per_enc && f.lsda_enc == g.lsda_enc && f.ra == g.ra && f.per_text == g.per_text && std::equal(g.ops.begin(), g.ops.begin() + (long)c.n, f.ops.begin())) { cie = &c; break; }
            }
            if (!cie) {
                add_align(4, 0, 1, 0, true);
                const int at = here(), after = new_label(), end = new_label();
                difference(end, after, 4);
                place(after);
                put(eh ? 0 : 0xFFFFFFFFu, 4);
                byte(1);
                if (eh) byte('z');
                if (eh && f.per_enc != 0xFF) byte('P');
                if (eh && f.lsda_enc != 0xFF) byte('L');
                if (eh) byte('R');
                if (f.signal) byte('S');
                byte(0);
                uleb(1);
                sleb(-8);
                byte((uint8_t)f.ra);
                if (eh) {
                    const int per_size = f.per_enc == 0xFF ? 0 : (f.per_enc & 7) == 3 ? 4 : 8;
                    uleb(1 + (f.per_enc != 0xFF ? 1 + per_size : 0) + (f.lsda_enc != 0xFF));
                    if (per_size) { byte(f.per_enc); pointer(f.per, per_size, f.per_enc & 0x10); }
                    if (f.lsda_enc != 0xFF) byte(f.lsda_enc);
                    byte(0x1B); // addresses are relative to themselves, in 4 bytes
                }
                for (size_t k = 0; k < h; k++) if (!put_cfa(f.ops[k])) return;
                add_align(eh ? 4 : 8, 0, 1, 0, true);
                place(end);
                cies.push_back({at, &f, h});
                cie = &cies.back();
            }
            const int after = new_label(), end = new_label();
            difference(end, after, 4);
            place(after);
            if (eh) difference(after, cie->sym, 4);
            else { Val v; v.sym = cie->sym; pointer(v, 4, false); }
            Val s;
            s.sym = f.start;
            pointer(s, eh ? 4 : 8, eh);
            difference(f.end, f.start, eh ? 4 : 8);
            if (eh) {
                const int n = f.lsda_enc == 0xFF ? 0 : (f.lsda_enc & 7) == 3 ? 4 : 8;
                uleb(n);
                if (n) pointer(f.lsda, n, f.lsda_enc & 0x10);
            }
            for (size_t k = cie->n; k < f.ops.size(); k++) if (!put_cfa(f.ops[k])) return;
            add_align(eh && i + 1 < fdes.size() ? 4 : 8, 0, 1, 0, true);
            place(end);
        }
        (void)start_of_section;
    }
    void difference(int a, int b, int size) { Val v; v.sym = a; v.sub = b; Fix f; f.size = (uint8_t)size; f.val = v; const uint32_t at = pos(); put(0, size); add_fix(f, at, at); }

    // ---- layout ----
    static void put_nops(std::vector<uint8_t>& out, uint32_t n, bool lead, int md = 64) {
        static const uint8_t NOPS[12][11] = {{}, {0x90}, {0x66, 0x90}, {0x0F, 0x1F, 0x00}, {0x0F, 0x1F, 0x40, 0}, {0x0F, 0x1F, 0x44, 0, 0}, {0x66, 0x0F, 0x1F, 0x44, 0, 0}, {0x0F, 0x1F, 0x80, 0, 0, 0, 0}, {0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0},
            {0x66, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0}, {0x66, 0x2E, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0}, {0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0, 0, 0, 0, 0}};
        if (lead && n) { out.push_back(0x90); n--; }
        if (md == 16) { out.insert(out.end(), n, 0x90); return; } // the longer ones mean something else there
        if (n > 77) { // jump over many of them
            if (n - 2 <= 127) { out.push_back(0xEB); out.push_back((uint8_t)(n -= 2)); }
            else { n -= 5; out.push_back(0xE9); for (int i = 0; i < 4; i++) out.push_back((uint8_t)(n >> (8 * i))); }
        }
        for (uint32_t k = n % 11 ? n % 11 : n ? 11 : 0; n; n -= k, k = 11) out.insert(out.end(), NOPS[k], NOPS[k] + k);
    }

    // Where a jump goes, if that is in its own section and nothing can put another definition in its place.
    bool jump_target(const Val& v, int section, int64_t& to, int* sym = nullptr) {
        const Result r = resolve(v);
        if (v.mod || !r.ok || r.kind != Result::Place || r.sub || r.base != section) return false;
        const Symbol& s = symbols[r.sym];
        to = r.c;
        if (sym) *sym = r.sym;
        return s.bind != STB_WEAK && s.type != STT_GNU_IFUNC;
    }

    bool layout() {
        for (int i : locals_known) {
            Symbol& s = symbols[i];
            if (s.def != Symbol::Common) continue;
            if (s.local) place_common(i); else if (s.bind == STB_LOCAL) s.bind = STB_GLOBAL;
        }
        for (Seg& g : segs) { Frag& f = g.frags.back(); f.len = (uint32_t)g.data.size() - f.start; }
        for (Section& s : sections) {
            std::stable_sort(s.segs.begin(), s.segs.end(), [&](int a, int b) { return segs[a].number < segs[b].number; });
            // The name of a section stands for its beginning.
            const auto it = names.find(s.name);
            if (it == names.end() || symbols[it->second].def != Symbol::Undefined) continue;
            Symbol& y = symbols[it->second];
            y.def = Symbol::Label;
            y.section_name = true;
            y.seg = s.segs[0];
            y.frag = y.off = 0;
        }
        laid_out = true;
        // Jumps start short and only ever grow, so this ends unless a size depends on itself.
        for (int pass = 0;; pass++) {
            bool changed = false;
            std::string problem;
            const Frag* at = nullptr;
            for (size_t si = 0; si < sections.size(); si++) {
                uint64_t base = 0;
                uint32_t region = 0;
                for (int gi : sections[si].segs) {
                    Seg& g = segs[gi];
                    const uint32_t old_base = g.base;
                    if (g.base != base) { g.base = (uint32_t)base; changed = true; }
                    uint64_t a = 0;
                    for (Frag& f : g.frags) {
                        const int64_t old = (int64_t)old_base + f.addr;
                        if (f.addr != a) { f.addr = (uint32_t)a; changed = true; }
                        a += f.len;
                        f.region = region;
                        if (f.kind == Frag::Align || f.kind == Frag::Org) region++;
                        int64_t n = 0;
                        auto bad = [&](const char* m) { if (problem.empty()) { problem = m; at = &f; } };
                        switch (f.kind) {
                            case Frag::None: break;
                            case Frag::Jump: {
                                int64_t to;
                                int y;
                                if (!f.is_long && !jump_target(f.val, (int)si, to, &y)) f.is_long = true;
                                if (!f.is_long && pass > 0) { // before that, no address after this one is known
                                    while (symbols[y].def == Symbol::Equ) y = symbols[y].a.sym;
                                    const Seg& tg = segs[symbols[y].seg];
                                    const Frag* t = &tg.frags[symbols[y].frag];
                                    if (&tg == &g ? t > &f : tg.number > g.number) { // still has its address of the last pass
                                        if (t->region == f.region) to += (int64_t)(base + a - f.len) - old; // it will move as far as this jump has
                                        else if (to < (int64_t)(base + a)) to = (int64_t)(base + a) + 2; // an alignment in between may take that up: look again in the next pass
                                    }
                                    to -= (int64_t)(base + a) + 2;
                                    f.is_long = to != (int8_t)to;
                                }
                                n = !f.is_long ? 2 : (f.op == 0xEB ? 1 : 2) + (f.mode == 16 ? 2 : 4);
                                break;
                            }
                            case Frag::Align: {
                                n = (int64_t)((0 - (base + a)) & (f.to - 1));
                                if (f.max && (uint64_t)n > f.max) n = 0;
                                if (n % f.unit) bad("the space to fill is not a multiple of the fill value's size");
                                break;
                            }
                            case Frag::Space: {
                                const Result r = resolve(f.val);
                                if (!r.ok || r.kind != Result::Abs || r.sub) { bad("the size is not a constant"); break; }
                                n = r.c * f.unit;
                                if (n < 0) { bad("negative size"); n = 0; }
                                break;
                            }
                            case Frag::Org: {
                                const Result r = resolve(f.val);
                                if (!r.ok || r.sub || (r.kind != Result::Abs && !(r.kind == Result::Place && r.base == (int64_t)si))) { bad("`.org' needs an address in this section"); break; }
                                n = r.c - (int64_t)(base + a);
                                if (n < 0) { bad("`.org' can't go backwards"); n = 0; }
                                break;
                            }
                            case Frag::Leb: case Frag::Advance: {
                                const Result r = resolve(f.val);
                                if (!r.ok || r.kind != Result::Abs || r.sub) { bad("the value is not a constant"); break; }
                                std::vector<uint8_t> b;
                                if (f.kind == Frag::Leb) leb(b, r.c, f.sign); else { if (r.c < 0) bad("the code goes backwards"); put_advance(b, r.c); }
                                n = (int64_t)b.size();
                                break;
                            }
                        }
                        if ((uint64_t)n > 1u << 31) { bad("section too large"); n = 0; }
                        if (f.var != (uint32_t)n) { f.var = (uint32_t)n; changed = true; }
                        a += (uint64_t)n;
                    }
                    base += a;
                }
                if (base > 1u << 31) return fail_at("", "section `" + sections[si].name + "' is too large");
                if (sections[si].size != base) { sections[si].size = base; changed = true; }
            }
            if (pass == 0) continue;
            if (!changed) return problem.empty() || fail_at(at->text, problem, at->line);
            if (pass > 500) return fail_at(at ? at->text : "", "sizes depend on each other");
        }
    }

    // ---- relocations ----
    static uint32_t reloc_type(const Fix& f, bool pcrel, bool branch, bool plain, int md) {
        const int z = f.size;
        switch (f.val.mod) {
            case MOD_NONE:
                if (pcrel) return z == 8 ? REL_PC64 : z == 4 ? (branch && plain && md == 64 ? REL_PLT32 : REL_PC32) : z == 2 ? REL_PC16 : z == 1 ? REL_PC8 : 0;
                return z == 8 ? REL_64 : z == 4 ? (f.sign ? REL_32S : REL_32) : z == 2 ? REL_16 : z == 1 ? REL_8 : 0;
            case MOD_PLT: return z == 4 ? REL_PLT32 : 0;
            case MOD_GOT: return z == 8 ? REL_GOT64 : z == 4 && !pcrel ? REL_GOT32 : 0;
            case MOD_GOTOFF: return z == 8 ? REL_GOTOFF64 : 0;
            case MOD_GOTPCREL: return z == 8 ? REL_GOTPCREL64 : z != 4 ? 0 : f.relax == 2 ? REL_REX_GOTPCRELX : f.relax == 1 ? REL_GOTPCRELX : REL_GOTPCREL;
            case MOD_GOTPCREL_NORELAX: return z == 4 ? REL_GOTPCREL : 0;
            case MOD_GOTPLT: return z == 8 ? REL_GOTPLT64 : 0;
            case MOD_PLTOFF: return z == 8 ? REL_PLTOFF64 : 0;
            case MOD_TPOFF: case MOD_NTPOFF: return z == 8 ? REL_TPOFF64 : z == 4 && !pcrel ? REL_TPOFF32 : 0;
            case MOD_DTPOFF: return z == 8 ? REL_DTPOFF64 : z == 4 && !pcrel ? REL_DTPOFF32 : 0;
            case MOD_GOTTPOFF: return z == 4 && pcrel ? REL_GOTTPOFF : 0;
            case MOD_TLSGD: return z == 4 && pcrel ? REL_TLSGD : 0;
            case MOD_TLSLD: return z == 4 && pcrel ? REL_TLSLD : 0;
            case MOD_TLSDESC: return z == 4 && pcrel ? REL_GOTPC32_TLSDESC : 0;
            case MOD_TLSCALL: return REL_TLSDESC_CALL;
            case MOD_SIZE: return z == 8 ? REL_SIZE64 : z == 4 ? REL_SIZE32 : 0;
        }
        return 0;
    }

    void store(Section& s, uint64_t at, uint64_t v, int size) { for (int i = 0; i < size; i++) s.out[at + (size_t)i] = (uint8_t)(v >> (8 * i)); }
    static bool in_range(int64_t v, int size, bool is_signed) {
        if (size >= 8) return true;
        const int64_t lim = int64_t(1) << (8 * size - 1);
        return v >= -lim && v < (is_signed ? lim : 2 * lim);
    }

    // Fills in the field at address `at`, or leaves it to the linker.
    bool apply(int section, const Fix& f, uint64_t at, int32_t end, bool branch, bool jump, int md, std::string_view text, int ln) {
        Section& s = sections[section];
        Result r = resolve(f.val);
        if (!r.ok) return fail_at(text, "this expression can't be computed or left to the linker", ln);
        if (r.sym >= 0 && symbols[r.sym].reg) return fail_at(text, "a register has no value that is known here", ln);
        if (f.raw) {
            if (r.sub || r.sym < 0) return fail_at(text, "`.reloc' needs a symbol", ln);
            symbols[r.sym].needed = true;
            s.relocs.push_back({at, r.sym, -1, f.raw, r.c - (r.kind == Result::Place ? symbol_address(r.sym) : 0)});
            return true;
        }
        bool pcrel = f.pcrel;
        int64_t add = pcrel ? -(int64_t)end : 0;
        if (r.sub) { // x - place: relative to here if the place is in this section
            if (r.sub_base != section || pcrel || r.kind == Result::Abs) {
                if (!(pcrel || r.sub_base != section)) return fail_at(text, "a negative address can't be left to the linker", ln);
                return fail_at(text, "the difference of places in two other sections is not known", ln);
            }
            pcrel = true;
            add += (int64_t)at - r.sub_c;
        }
        if (r.kind == Result::Abs && !f.val.mod) {
            if (!pcrel) {
                if (!in_range(r.c, f.size, f.sign)) return fail_at(text, "value out of range", ln);
                store(s, at, (uint64_t)r.c, f.size);
                return true;
            }
            const uint32_t t = reloc_type(f, true, false, false, md);
            s.relocs.push_back({at, -1, -1, t, r.c + add});
            return true;
        }
        if (r.sym < 0) return fail_at(text, "`@' needs a symbol", ln);
        const Symbol& y = symbols[r.sym];
        if (r.kind == Result::Place && !f.val.mod && f.pcrel && r.base == section && y.type != STT_GNU_IFUNC && (y.bind == STB_LOCAL || (jump && y.bind != STB_WEAK))) {
            const int64_t v = r.c + add - (int64_t)at;
            if (!in_range(v, f.size, true)) return fail_at(text, "the target is too far away", ln);
            store(s, at, (uint64_t)v, f.size);
            return true;
        }
        const int64_t value = r.kind == Result::Place ? symbol_address(r.sym) : 0, own = r.c - value; // own: what the text adds to the symbol
        Fix g = f;
        uint32_t t;
        if (y.name == "_GLOBAL_OFFSET_TABLE_" && !f.val.mod && pcrel) t = f.size == 8 ? REL_GOTPC64 : f.size == 4 ? REL_GOTPC32 : 0;
        else t = reloc_type(g, pcrel, branch, own == 0 && (r.kind == Result::Ext || y.bind != STB_LOCAL), md);
        if (!t) return fail_at(text, "there is no relocation for this expression in a field of " + std::to_string(f.size) + " bytes", ln);
        if ((t == REL_TPOFF32 || t == REL_DTPOFF32 || t == REL_GOT32) && !f.sign && t != REL_DTPOFF32 && !f.pcrel && (text.empty() || text[0] != '.')) return fail_at(text, "the field is not sign-extended, but the relocation is", ln);
        const bool merged = r.kind == Result::Place && (sections[(size_t)r.base].flags & SHF_M) && (pcrel || own != 0);
        const bool by_symbol = r.kind == Result::Ext || y.bind != STB_LOCAL || (f.val.mod && f.val.mod != MOD_PLT) || y.type == STT_GNU_IFUNC || y.type == STT_TLS || merged;
        if (by_symbol) { symbols[r.sym].needed = true; s.relocs.push_back({at, r.sym, -1, t, own + add}); }
        else s.relocs.push_back({at, -1, (int)r.base, t, r.c + add});
        return true;
    }
    int64_t symbol_address(int i) { Val v; v.sym = i; return resolve(v).c; }

    bool relocate() {
        for (size_t si = 0; si < sections.size(); si++) {
            Section& s = sections[si];
            const bool empty = s.type == SHT_NOBITS;
            if (!empty) s.out.reserve(s.size);
            for (int gi : s.segs) {
                Seg& g = segs[gi];
                if (empty) { if (!g.data.empty() && std::any_of(g.data.begin(), g.data.end(), [](uint8_t b) { return b != 0; })) return fail_at("", "data in section `" + s.name + "', which has none"); continue; }
                for (const Frag& f : g.frags) {
                    s.out.insert(s.out.end(), g.data.begin() + f.start, g.data.begin() + f.start + f.len);
                    const uint64_t at = s.out.size();
                    switch (f.kind) {
                        case Frag::None: break;
                        case Frag::Jump: {
                            if (!f.is_long) {
                                int64_t to = 0;
                                jump_target(f.val, (int)si, to);
                                s.out.push_back(f.op);
                                s.out.push_back((uint8_t)(to - (int64_t)at - 2));
                                break;
                            }
                            if (f.op == 0xEB) s.out.push_back(0xE9); else { s.out.push_back(0x0F); s.out.push_back(f.op + 0x10); }
                            Fix x;
                            x.size = f.mode == 16 ? 2 : 4;
                            x.pcrel = x.sign = true;
                            x.val = f.val;
                            const uint64_t field = s.out.size();
                            s.out.insert(s.out.end(), x.size, 0);
                            if (!apply((int)si, x, field, x.size, true, true, f.mode, f.text, f.line)) return false;
                            break;
                        }
                        case Frag::Align:
                            if (f.nops) put_nops(s.out, f.var, f.lead, f.mode);
                            else {
                                for (uint32_t i = 0; i < f.var; i++) s.out.push_back((uint8_t)(f.fill >> (8 * (i % f.unit))));
                            }
                            break;
                        case Frag::Space: for (uint32_t i = 0; i < f.var; i++) s.out.push_back((uint8_t)((uint64_t)f.fill >> (8 * (i % f.unit)))); break;
                        case Frag::Org: s.out.insert(s.out.end(), f.var, (uint8_t)f.fill); break;
                        case Frag::Leb: leb(s.out, resolve(f.val).c, f.sign); break;
                        case Frag::Advance: put_advance(s.out, resolve(f.val).c); break;
                    }
                    if (s.out.size() != at + f.var) return fail_at(f.text, "internal error: the layout is not stable", f.line);
                }
            }
            if (empty) { for (int gi : s.segs) if (!segs[gi].fixes.empty()) return fail_at("", "data in section `" + s.name + "', which has none"); continue; }
            for (int gi : s.segs) {
                const Seg& g = segs[gi];
                for (const Fixup& x : g.fixes) {
                    const Frag& f = g.frags[x.frag];
                    if (!apply((int)si, x.f, g.base + f.addr + (x.at - f.start), x.end, x.branch, false, x.mode, std::string_view(fix_text).substr(x.text, x.text_len), x.line)) return false;
                }
            }
            const auto first = [](const Reloc& a, const Reloc& b) { return a.off < b.off; };
            if (!std::is_sorted(s.relocs.begin(), s.relocs.end(), first)) std::stable_sort(s.relocs.begin(), s.relocs.end(), first);
        }
        return true;
    }

    // ---- the object file ----
    struct Shdr { uint32_t name, type; uint64_t flags, addr, off, size; uint32_t link, info; uint64_t align, entsize; };
    struct Sym { uint32_t name; uint8_t info, other; uint16_t shndx; uint64_t value, size; };
    struct Rela { uint64_t off, info; int64_t add; };

    template <class Name> bool write_elf32(std::vector<uint8_t>& obj, std::vector<Shdr>& sh, const std::vector<Sym>& syms, uint32_t first_global, uint32_t first_section_sym, size_t ngroups, std::string& shstr, std::string& str, Name name) {
        struct Shdr32 { uint32_t name, type, flags, addr, off, size, link, info, align, entsize; };
        struct Sym32 { uint32_t name, value, size; uint8_t info, other; uint16_t shndx; };
        struct Rel32 { uint32_t off, info; };
        static_assert(sizeof(Shdr32) == 40 && sizeof(Sym32) == 16 && sizeof(Rel32) == 8, "ELF32 layout");
        if (ngroups) return fail_at("", "section groups are not supported in a 32-bit object");
        obj.assign(52, 0);
        auto add = [&](const void* p, size_t size, uint64_t align) { while (obj.size() & (align - 1)) obj.push_back(0); const uint64_t o = obj.size(); obj.insert(obj.end(), (const uint8_t*)p, (const uint8_t*)p + size); return o; };
        uint32_t symtab = 1 + (uint32_t)sections.size();
        for (const Section& s : sections) symtab += !s.relocs.empty();
        for (const Section& s : sections) {
            if (s.link >= 0) return fail_at("", "linked sections are not supported in a 32-bit object");
            const uint64_t o = add(s.out.data(), s.out.size(), std::max<uint64_t>(1, std::min<uint64_t>(s.align, 4096)));
            sh.push_back({name(shstr, s.name), s.type, s.flags, 0, o, s.size, 0, 0, s.align, s.entsize});
        }
        for (const Section& s : sections) if (!s.relocs.empty()) {
            std::vector<Rel32> v;
            for (const Reloc& r : s.relocs) v.push_back({(uint32_t)r.off, (r.sym >= 0 ? symbols[r.sym].elf : r.section >= 0 ? first_section_sym + (uint32_t)r.section : 0) << 8 | r.type});
            sh.push_back({name(shstr, ".rel" + s.name), 9, SHF_INFO, 0, add(v.data(), v.size() * sizeof(Rel32), 4), v.size() * sizeof(Rel32), symtab, s.shndx, 4, sizeof(Rel32)});
        }
        std::vector<Sym32> sy;
        for (const Sym& s : syms) sy.push_back({s.name, (uint32_t)s.value, (uint32_t)s.size, s.info, s.other, s.shndx});
        sh.push_back({name(shstr, ".symtab"), SHT_SYMTAB, 0, 0, add(sy.data(), sy.size() * sizeof(Sym32), 4), sy.size() * sizeof(Sym32), symtab + 1, first_global, 4, sizeof(Sym32)});
        sh.push_back({name(shstr, ".strtab"), SHT_STRTAB, 0, 0, add(str.data(), str.size(), 1), str.size(), 0, 0, 1, 0});
        const uint32_t nm = name(shstr, ".shstrtab");
        sh.push_back({nm, SHT_STRTAB, 0, 0, add(shstr.data(), shstr.size(), 1), shstr.size(), 0, 0, 1, 0});
        std::vector<Shdr32> out;
        for (const Shdr& s : sh) out.push_back({s.name, s.type, (uint32_t)s.flags, (uint32_t)s.addr, (uint32_t)s.off, (uint32_t)s.size, s.link, s.info, (uint32_t)s.align, (uint32_t)s.entsize});
        const uint32_t shoff = (uint32_t)add(out.data(), out.size() * sizeof(Shdr32), 4);
        uint8_t* h = obj.data();
        const uint8_t ident[] = {0x7F, 'E', 'L', 'F', 1, 1, 1};
        memcpy(h, ident, sizeof ident);
        auto w16 = [&](int o, uint16_t v) { memcpy(h + o, &v, 2); };
        w16(16, 1); w16(18, 3); h[20] = 1; // EM_386
        memcpy(h + 32, &shoff, 4);
        w16(40, 52); w16(46, 40); w16(48, (uint16_t)out.size()); w16(50, (uint16_t)(out.size() - 1));
        return true;
    }

    bool write_elf(std::vector<uint8_t>& obj) {
        for (const auto& v : symvers) { // name@VERSION
            const std::string base = v.second;
            const size_t at = base.find('@');
            if (symbols[v.first].def == Symbol::Undefined) {
                std::string n = base;
                if (n.compare(at, 3, "@@@") == 0) n.erase(at + 1, 2);
                symbols[v.first].version = n;
            } else {
                std::string n = base;
                if (n.compare(at, 3, "@@@") == 0) n.erase(at + 1, 1);
                Symbol c;
                c.name = n;
                c.def = Symbol::Equ;
                c.a.sym = v.first;
                c.bind = symbols[v.first].bind;
                symbols.push_back(c);
            }
        }
        std::vector<Shdr> sh(1);
        std::string shstr(1, '\0'), str(1, '\0');
        auto name = [](std::string& t, const std::string& s) { const uint32_t o = (uint32_t)t.size(); t += s; t += '\0'; return o; };
        // Groups come before their members.
        std::vector<std::pair<std::string, std::vector<uint32_t>>> groups;
        std::vector<bool> comdat;
        for (const Section& s : sections) if (!s.group.empty()) {
            bool known = false;
            for (const auto& g : groups) known |= g.first == s.group;
            if (!known) { groups.push_back({s.group, {}}); comdat.push_back(s.comdat); }
        }
        uint32_t n = 1 + (uint32_t)groups.size();
        for (Section& s : sections) s.shndx = n++;
        if (n + sections.size() + 3 >= 0xFF00) return fail_at("", "too many sections");
        for (Section& s : sections) for (auto& g : groups) if (g.first == s.group) g.second.push_back(s.shndx);

        if (elf32) {
            // The object has no field for what is added to a symbol: it is where the relocation applies.
            for (Section& s : sections) for (Reloc& r : s.relocs) {
                static const struct { uint32_t from, to; int size; } types[] = {{REL_32, 1, 4}, {REL_32S, 1, 4}, {REL_PC32, 2, 4}, {REL_PLT32, 2, 4}, {REL_GOT32, 3, 4}, {REL_16, 20, 2}, {REL_PC16, 21, 2}, {REL_8, 22, 1}, {REL_PC8, 23, 1}};
                int size = 0;
                for (const auto& t : types) if (t.from == r.type) { r.type = t.to; size = t.size; break; }
                if (!size) return fail_at("", std::string("a 32-bit object can't have a relocation of type ") + std::to_string(r.type));
                store(s, r.off, (uint64_t)r.add, size);
            }
        }

        // Symbols: local ones first
        std::vector<Sym> local(1), global;
        for (const auto& f : files) local.push_back({name(str, f), STT_FILE, 0, 0xFFF1, 0, 0});
        const uint32_t first_section_sym = (uint32_t)local.size();
        for (const Section& s : sections) local.push_back({0, STT_SECTION, 0, (uint16_t)s.shndx, 0, 0});
        std::vector<int> global_ids;
        for (size_t i = 0; i < symbols.size(); i++) {
            Symbol& s = symbols[i];
            if (s.reg || s.section_name || (s.name.empty() && !s.needed)) continue;
            Sym y{0, 0, s.vis, 0, 0, 0};
            uint8_t type = s.type, bind = s.bind;
            const Symbol* sized = &s;
            if (s.def == Symbol::Undefined) {
                if (!s.needed && !s.vis && (!s.explicit_bind || bind == STB_WEAK)) continue;
                if (bind == STB_LOCAL) bind = STB_GLOBAL;
            } else if (s.def == Symbol::Common) {
                y.shndx = 0xFFF2;
                y.value = s.align;
            } else {
                if (s.name.compare(0, 2, ".L") == 0 && !s.needed && !s.explicit_bind) continue;
                Val v;
                v.sym = (int)i;
                const Result r = resolve(v);
                if (!r.ok || r.sub || r.kind == Result::Ext) {
                    if (r.ok && !r.sub && (part_of_file || bind == STB_LOCAL)) continue; // another name for a symbol from elsewhere, which the relocations use
                    return fail_at("", "the value of symbol `" + s.name + "' is not known");
                }
                y.value = (uint64_t)r.c;
                if (r.kind == Result::Place && sections[(size_t)r.base].flags & SHF_T) type = STT_TLS;
                y.shndx = r.kind == Result::Abs ? 0xFFF1 : (uint16_t)sections[(size_t)r.base].shndx;
                if (s.def == Symbol::Equ && s.op == O_NONE && s.a.sym >= 0 && s.a.sub < 0) { // an alias is like its target
                    const Symbol* t = &symbols[s.a.sym];
                    while (t->def == Symbol::Equ && t->op == O_NONE && t->a.sym >= 0 && t->a.sub < 0) t = &symbols[t->alias_of >= 0 && !symbols[t->alias_of].name.empty() && symbols[t->alias_of].type ? t->a.sym : t->a.sym];
                    if (!type) type = t->type;
                    if (!s.has_size) sized = t;
                }
            }
            if (sized->has_size) {
                const Result z = resolve(sized->size);
                if (!z.ok || z.kind != Result::Abs || z.sub) return fail_at("", "the size of symbol `" + s.name + "' is not a constant");
                y.size = (uint64_t)z.c;
            }
            y.name = name(str, !s.version.empty() ? s.version : s.name.empty() ? ".Ltmp" + std::to_string(i) : s.name);
            y.info = (uint8_t)(bind << 4 | type);
            if (bind == STB_LOCAL) { s.elf = (uint32_t)local.size(); local.push_back(y); }
            else { s.elf = (uint32_t)global.size(); global_ids.push_back((int)i); global.push_back(y); }
        }
        std::vector<uint32_t> signature(groups.size());
        for (size_t g = 0; g < groups.size(); g++) {
            const auto it = names.find(groups[g].first);
            if (it != names.end() && symbols[it->second].elf | (it != names.end() && symbols[it->second].bind != STB_LOCAL)) { signature[g] = ~(uint32_t)it->second; continue; }
            signature[g] = (uint32_t)local.size();
            local.push_back({name(str, groups[g].first), 0, 0, (uint16_t)(g + 1), 0, 0});
        }
        const uint32_t first_global = (uint32_t)local.size();
        for (int i : global_ids) symbols[i].elf += first_global;
        for (auto& g : signature) if ((int32_t)g < 0) g = symbols[~g].elf;
        local.insert(local.end(), global.begin(), global.end());

        if (elf32) return write_elf32(obj, sh, local, first_global, first_section_sym, groups.size(), shstr, str, name);
        obj.assign(64, 0);
        auto add = [&](const void* p, size_t size, uint64_t align) { while (obj.size() & (align - 1)) obj.push_back(0); const uint64_t o = obj.size(); obj.insert(obj.end(), (const uint8_t*)p, (const uint8_t*)p + size); return o; };
        const uint32_t symtab = n + (uint32_t)std::count_if(sections.begin(), sections.end(), [](const Section& s) { return !s.relocs.empty(); });
        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<uint32_t> w{comdat[g] ? 1u : 0u};
            for (uint32_t m : groups[g].second) w.push_back(m);
            for (uint32_t k = 0, r = n; k < sections.size(); k++) if (!sections[k].relocs.empty()) { if (sections[k].group == groups[g].first) w.push_back(r); r++; }
            sh.push_back({name(shstr, ".group"), SHT_GROUP, 0, 0, add(w.data(), w.size() * 4, 4), w.size() * 4, symtab, signature[g], 4, 4});
        }
        for (const Section& s : sections) {
            uint32_t link = 0;
            if (s.link >= 0) {
                if (symbols[s.link].def != Symbol::Label) return fail_at("", "section `" + s.name + "' is linked to a symbol that isn't defined here");
                link = sections[segs[symbols[s.link].seg].section].shndx;
            }
            const uint64_t o = add(s.out.data(), s.out.size(), std::max<uint64_t>(1, std::min<uint64_t>(s.align, 4096)));
            sh.push_back({name(shstr, s.name), s.type, s.flags | (s.group.empty() ? 0 : SHF_G), 0, o, s.size, link, 0, s.align, s.entsize});
        }
        for (const Section& s : sections) if (!s.relocs.empty()) {
            std::vector<Rela> v;
            v.reserve(s.relocs.size());
            for (const Reloc& r : s.relocs) v.push_back({r.off, (uint64_t)(r.sym >= 0 ? symbols[r.sym].elf : r.section >= 0 ? first_section_sym + (uint32_t)r.section : 0) << 32 | r.type, r.add});
            sh.push_back({name(shstr, ".rela" + s.name), SHT_RELA, SHF_INFO | (s.group.empty() ? 0 : SHF_G), 0, add(v.data(), v.size() * sizeof(Rela), 8), v.size() * sizeof(Rela), symtab, s.shndx, 8, sizeof(Rela)});
        }
        sh.push_back({name(shstr, ".symtab"), SHT_SYMTAB, 0, 0, add(local.data(), local.size() * sizeof(Sym), 8), local.size() * sizeof(Sym), symtab + 1, first_global, 8, sizeof(Sym)});
        sh.push_back({name(shstr, ".strtab"), SHT_STRTAB, 0, 0, add(str.data(), str.size(), 1), str.size(), 0, 0, 1, 0});
        const uint32_t nm = name(shstr, ".shstrtab");
        sh.push_back({nm, SHT_STRTAB, 0, 0, add(shstr.data(), shstr.size(), 1), shstr.size(), 0, 0, 1, 0});
        const uint64_t shoff = add(sh.data(), sh.size() * sizeof(Shdr), 8);
        static_assert(sizeof(Shdr) == 64 && sizeof(Sym) == 24 && sizeof(Rela) == 24, "ELF64 layout");
        uint8_t* h = obj.data();
        const uint8_t ident[] = {0x7F, 'E', 'L', 'F', 2, 1, 1};
        memcpy(h, ident, sizeof ident);
        auto w16 = [&](int o, uint16_t v) { memcpy(h + o, &v, 2); };
        w16(16, 1); w16(18, 62); h[20] = 1;
        memcpy(h + 40, &shoff, 8);
        w16(52, 64); w16(58, 64); w16(60, (uint16_t)sh.size()); w16(62, (uint16_t)(sh.size() - 1));
        return true;
    }
};

} // namespace x86as
