#pragma once
// What a piece of text means for the pieces around it, see gpu_shared_text.hpp. Included by gpu_preprocess.hpp.

// What the text of a chunk means for the ones around it
struct StChunk {
    int32_t depth;     // `{` minus `}`
    uint8_t first;     // StFirst
    uint8_t last;      // the last character that isn't space or a comment; `;` after a line with a directive
    uint8_t old_style; // maybe there is a `int f(a, b) int a; char b; { }`
    uint8_t pad;
    uint64_t hash[2];  // of the text
};
enum StFirst : uint8_t { STF_NONE = 0, STF_OTHER, STF_BRACE, STF_TYPE, STF_DECL, STF_HASH }; // nothing at all; `{`; `int` and the like; a word only a new declaration begins with; `#`

__host__ __device__ __forceinline__ uint64_t st_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h ^= h >> 32; h *= 0xd6e8feb86659fd93ull; h ^= h >> 32;
    return h;
}

__host__ __device__ __forceinline__ bool st_is_word(const char* s, uint32_t n, const char* word) { return dev_streq_cstr(s, n, word); }

__host__ __device__ __forceinline__ bool st_is_type(const char* w, uint32_t n) {
    return st_is_word(w, n, "struct") || st_is_word(w, n, "void") || st_is_word(w, n, "int") || st_is_word(w, n, "enum") || st_is_word(w, n, "union") || st_is_word(w, n, "unsigned") || st_is_word(w, n, "char") ||
           st_is_word(w, n, "long") || st_is_word(w, n, "_Bool") || st_is_word(w, n, "signed") || st_is_word(w, n, "short") || st_is_word(w, n, "float") || st_is_word(w, n, "double");
}

__host__ __device__ inline StChunk st_describe(const char* s, uint32_t end, uint32_t len) { // `end` bytes of `len` are there
    StChunk r{};
    uint64_t h0 = len, h1 = ~(uint64_t)len;
    for (uint32_t p = 0u; p < end; p += 8u) {
        uint64_t v = 0u;
        if (p + 8u <= end) __builtin_memcpy(&v, s + p, 8u);
        else for (uint32_t b = 0u; p + b < end; b++) v |= (uint64_t)(uint8_t)s[p + b] << (8u * b);
        h0 = st_mix(h0, v);
        h1 = (h1 ^ v) * 0x9fb21c651e98df25ull; h1 ^= h1 >> 29;
    }
    r.hash[0] = h0; r.hash[1] = h1;
    int parens = 0;
    bool line_start = true, call = false, was_call = false; // call: the open parenthesis follows a name; was_call: the last `)` closed such a one
    uint32_t word_s = 0u, word_e = 0u; // the last word
    auto token = [&](uint8_t first) { if (r.first == STF_NONE) r.first = first; line_start = false; };
    for (uint32_t p = 0u; p < end;) {
        const char ch = s[p];
        if (ch == '\n') { line_start = true; p++; continue; }
        if (is_space_ch((unsigned char)ch) || ch == PP_PAINT || ch == '\\') { p++; continue; }
        if (ch == '/' && p + 1u < end && s[p + 1u] == '/') { while (p < end && s[p] != '\n') p++; continue; }
        if (ch == '/' && p + 1u < end && s[p + 1u] == '*') { for (p += 2u; p + 1u < end && !(s[p] == '*' && s[p + 1u] == '/');) p++; p += 2u; continue; }
        if (ch == '#' && line_start) {
            token(STF_HASH);
            while (p < end && !(s[p] == '\n' && s[p - 1u] != '\\')) p++;
            r.last = ';';
            continue;
        }
        const bool after_call = was_call;
        was_call = false;
        if (is_ident_start_ch((unsigned char)ch) || is_digit_ch((unsigned char)ch)) {
            word_s = p;
            while (p < end && is_ident_cont_ch((unsigned char)s[p])) p++;
            word_e = p;
            const char* w = s + word_s;
            const uint32_t wl = word_e - word_s;
            const bool decl = st_is_word(w, wl, "static") || st_is_word(w, wl, "extern") || st_is_word(w, wl, "typedef") || st_is_word(w, wl, "inline") || st_is_word(w, wl, "__inline") ||
                              st_is_word(w, wl, "__inline__") || st_is_word(w, wl, "_Static_assert") || st_is_word(w, wl, "__extension__");
            token(decl ? STF_DECL : r.first == STF_NONE && st_is_type(w, len) ? STF_TYPE : STF_OTHER);
            if (after_call && r.depth == 0 && parens == 0 && !decl && !st_is_word(w, wl, "__attribute__") && !st_is_word(w, wl, "__attribute") && !st_is_word(w, wl, "__asm__") && !st_is_word(w, wl, "asm") && !st_is_word(w, wl, "__asm")) r.old_style = 1;
            r.last = 'a';
            continue;
        }
        token(ch == '{' ? STF_BRACE : STF_OTHER);
        r.last = (uint8_t)ch;
        if (ch == '"' || ch == '\'') {
            for (p++; p < end && s[p] != ch && s[p] != '\n';) p += s[p] == '\\' ? 2u : 1u;
            p++;
            continue;
        }
        if (ch == '{') r.depth++;
        else if (ch == '}') r.depth--;
        else if (ch == '(') {
            if (parens++ == 0) {
                uint32_t q = p;
                while (q > word_e && is_space_ch((unsigned char)s[q - 1u])) q--;
                const char* w = s + word_s;
                const uint32_t wl = word_e - word_s;
                call = wl && q == word_e && !st_is_word(w, wl, "__attribute__") && !st_is_word(w, wl, "__attribute") && !st_is_word(w, wl, "__typeof__") && !st_is_word(w, wl, "typeof") &&
                       !st_is_word(w, wl, "__typeof") && !st_is_word(w, wl, "_Alignas") && !st_is_word(w, wl, "__asm__") && !st_is_word(w, wl, "asm");
            }
        } else if (ch == ')' && parens > 0 && --parens == 0) was_call = call;
        p++;
    }
    if (was_call && r.depth == 0) r.old_style = 1; // the next chunk may go on with `int a;`
    return r;
}

// The preprocessor leaves room in front of each text that it makes, so that what it means is found out only once. The CPU
// does that for the texts that it makes: they are the largest ones, up to megabytes, which would take one lane too long.
struct StNote { uint64_t key; StChunk info; };
static constexpr uint32_t ST_NOTE = 32u;
static_assert(sizeof(StNote) <= ST_NOTE, "");
__host__ __device__ __forceinline__ uint64_t st_note_key(uint32_t len) { return 0x53e1f00dc0de0000ull ^ len; } // anything else: nobody has looked at the text
