#pragma once
// Walks an initializer (C99 6.7.8) and tells an emitter which value belongs to which object.
// Included by gpu_decl_pass.hpp. Global data, local variables and the length of `T a[] = ...`
// each have an emitter of their own:
//   int  strip_literal(tid)       steps over `(T)` and parentheses in front of `{`; returns how many `)` to close
//   bool whole(tid)               the expression at the cursor is a struct, not its first member
//   uint32_t flat_prefix(tid,off) may consume leading plain values of a braced array; returns how many
//   void value(c, fresh)          consumes one expression for a scalar, or a struct if whole() said so
//   void string(c, fresh)         consumes the string literals for an array of characters
//   void zero(off, size)          the object is initialized again
//   void replicate(off, size, n)  copies the element at off to the n elements after it
//   void skip()                   consumes a value that has no object
//   void touch(end)               an object that ends at this offset gets a value
//   void fail()                   the initializer does not fit the type
//   void too_deep()               out of stack
//   ltabs                         the names of the function around it, or null

struct InitChild {
    uint32_t tid;
    uint32_t off;
    uint8_t  bit_offset;
    uint8_t  bit_width; // 0: not a bit-field
};

template <class Emitter>
struct InitList {
    Emitter&   e;
    TokCursor& cur;
    TuEnv&     env;

    // Unions that got a value, with the member it was for. In `{ .a = 1, .b = 2 }` only the last member
    // counts, and the bytes of the others are zero again; `{ .s.x = 1, .s.y = 2 }` sets two parts of one.
    struct ActiveMember { uint32_t off, tid, idx; };
    ActiveMember active[4] = {};
    uint32_t     n_active  = 0;

    __device__ void select_member(uint32_t tid, uint32_t off, uint32_t idx) {
        for (uint32_t i = 0; i < n_active && i < 4u; i++) {
            if (active[i].off != off || active[i].tid != tid) continue;
            if (active[i].idx != idx) e.zero(off, env.types[tid].size);
            active[i].idx = idx;
            return;
        }
        active[n_active++ & 3u] = {off, tid, idx};
    }

    // Tokens at cur + n: `.name`, `[index]`, or the old `name:`
    __device__ bool at_designator(uint32_t n) const {
        const uint8_t k = cur.kind(n);
        return k == TK_DOT || k == TK_LBRACK || (k == TK_IDENT && cur.kind(n + 1u) == TK_COLON);
    }

    // `"abc"`, but not `"abc"[0]`; one pair of braces around it is allowed.
    __device__ bool at_string_for(uint32_t elem_tid) const {
        const TypeRec& et = env.types[elem_tid];
        uint32_t n = (cur.kind() == TK_LBRACE) ? 1u : 0u;
        if (cur.kind(n) != TK_STR || !ty_is_int(et)) return false;
        const bool wide = (cur.ts->d_flags[cur.pos + n] & TF_WIDE) != 0;
        if (wide ? et.size < 2 : (et.kind != TY_I8 && et.kind != TY_U8)) return false;
        const bool braced = n == 1u;
        n = cur.after_strings(cur.pos + n) - cur.pos;
        if (!braced) return cur.kind(n) != TK_LBRACK && cur.kind(n) != TK_PLUS && cur.kind(n) != TK_MINUS;
        if (cur.kind(n) == TK_COMMA) n++;
        return cur.kind(n) == TK_RBRACE;
    }

    __device__ uint32_t child_count(const TypeRec& t) const {
        if (t.kind == TY_VECTOR) return t.array_len;
        if (t.kind != TY_ARRAY) return t.members_count;
        return t.is_complete ? t.array_len : UINT32_MAX;
    }

    // Finds the member that `.name` designates in struct tid, or the unnamed struct that holds it.
    __device__ uint32_t find_member(const TypeRec& t, uint32_t name_pos, bool& direct) const {
        const uint64_t h = cur.vals[name_pos];
        const uint32_t len = cur.lens[name_pos];
        const char* name = cur.src + cur.offs[name_pos];
        for (uint32_t k = 0; k < t.members_count; k++) {
            const FieldRec& f = env.fields[t.members_start + k];
            if (!f.is_anon && f.name_hash == h && f.name_len == len &&
                dev_streq(tu_str_ptr(env, cur.ts->d_src, f.name_off), len, name, len)) { direct = true; return k; }
        }
        direct = false;
        for (uint32_t k = 0; k < t.members_count; k++) {
            const FieldRec& f = env.fields[t.members_start + k];
            FieldRec sub{}; uint32_t ex = 0;
            if (f.is_anon && tu_find_field(env, cur.ts->d_src, f.type_id, h, name, len, sub, ex)) return k;
        }
        return UINT32_MAX;
    }

    __device__ __noinline__ void object(const InitChild& c, bool fresh, int depth) {
        if (gpu_stack_low(env.stack_bytes)) { e.too_deep(); cur.pos = cur.end; return; }
        const TypeRec& t = env.types[c.tid];
        const bool agg = t.kind == TY_ARRAY || t.kind == TY_STRUCT || t.kind == TY_UNION;
        const bool vec = t.kind == TY_VECTOR; // has elements only in braces of its own
        int parens = ((agg || vec) && cur.kind() == TK_LPAREN) ? e.strip_literal(c.tid) : 0;
        e.touch(c.off + ((t.kind == TY_ARRAY && !t.is_complete) ? 0u : t.size));
        if (t.kind == TY_ARRAY && at_string_for(t.base)) {
            const bool braced = cur.match(TK_LBRACE);
            e.string(c, fresh);
            if (braced) { cur.match(TK_COMMA); cur.match(TK_RBRACE); }
        } else if (cur.kind() == TK_LBRACE) {
            const uint32_t m = cur.ts->d_match ? cur.ts->d_match[cur.pos] : UINT32_MAX;
            cur.pos++;
            if (agg || vec) {
                if (!fresh) e.zero(c.off, t.size);
                list(c.tid, c.off, true, false, true, depth + 1);
            } else if (cur.kind() != TK_RBRACE) {
                object(c, fresh, depth + 1);
                cur.match(TK_COMMA);
            }
            if (cur.kind() != TK_RBRACE) e.fail();
            if (m != UINT32_MAX && m < cur.end) cur.pos = m + 1u;
            else cur.match(TK_RBRACE);
        } else if (agg && !e.whole(c.tid)) {
            list(c.tid, c.off, false, false, fresh, depth + 1);
        } else {
            e.value(c, fresh);
        }
        while (parens > 0 && cur.match(TK_RPAREN)) parens--;
    }

    // Initializes the members of tid. Without braces of its own it stops at the end of the object, or
    // before a `,` that belongs to the list around it. `designated`: the cursor is at the rest of a
    // chain like `.a[1].b = `, which the caller started.
    __device__ __noinline__ void list(uint32_t tid, uint32_t off, bool braced, bool designated, bool fresh, int depth) {
        const TypeRec& t = env.types[tid];
        const bool is_array = t.kind == TY_ARRAY || t.kind == TY_VECTOR;
        const uint32_t n = child_count(t);
        uint32_t idx = (braced && is_array) ? e.flat_prefix(tid, off) : 0u;
        while (cur.pos < cur.end && !(braced && cur.kind() == TK_RBRACE)) {
            const uint32_t start = cur.pos;
            uint32_t last = 0;
            bool range = false, chain = false;
            if ((braced || designated) && at_designator(0)) {
                fresh = false;
                if (is_array) {
                    if (!cur.match(TK_LBRACK)) { e.fail(); return; }
                    idx = (uint32_t)eval_const_expr_lt(cur, env, e.ltabs, depth);
                    range = cur.match(TK_ELLIPSIS);
                    if (range) last = (uint32_t)eval_const_expr_lt(cur, env, e.ltabs, depth);
                    if (!cur.match(TK_RBRACK) || (range && last < idx)) { e.fail(); return; }
                } else {
                    const uint32_t name_pos = cur.pos + (cur.kind() == TK_DOT ? 1u : 0u);
                    bool direct = false;
                    idx = (cur.kinds[name_pos] == TK_IDENT) ? find_member(t, name_pos, direct) : UINT32_MAX;
                    if (idx == UINT32_MAX) { e.fail(); return; }
                    if (direct) {
                        cur.pos = name_pos + 1u;
                        cur.match(TK_COLON);
                    } else {
                        chain = true; // the unnamed member handles the same designator
                    }
                }
                if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) chain = true;
                if (!chain) cur.match(TK_ASSIGN); // `[1] 5` has none
            }
            designated = false;
            if (!is_array) while (idx < n && field_is_padding(env.fields[t.members_start + idx])) idx++;
            if (idx >= n) {
                if (!braced) return;
                e.skip();
            } else {
                InitChild c;
                if (is_array) {
                    c = {t.base, off + idx * env.types[t.base].size, 0, 0};
                } else {
                    const FieldRec& f = env.fields[t.members_start + idx];
                    c = {f.type_id, off + f.offset, f.bit_offset, f.bit_width};
                    if (t.kind == TY_UNION) select_member(tid, off, idx);
                }
                if (chain) list(c.tid, c.off, false, true, false, depth + 1);
                else object(c, fresh, depth + 1);
                if (range) {
                    if (last >= n) last = n - 1u;
                    const uint32_t esz = env.types[t.base].size;
                    if (last > idx) { e.replicate(c.off, esz, last - idx); e.touch(off + (last + 1u) * esz); }
                    idx = last;
                }
                idx = (t.kind == TY_UNION) ? n : idx + 1u;
            }
            if (cur.pos == start) { e.fail(); return; }
            if (cur.kind() != TK_COMMA) break;
            if (!braced) {
                if (!is_array) while (idx < n && field_is_padding(env.fields[t.members_start + idx])) idx++;
                if (idx >= n || cur.kind(1) == TK_RBRACE || at_designator(1)) return;
            }
            cur.pos++;
        }
    }
};

// Skips one expression of an initializer list.
__device__ __noinline__ static void skip_init_expr(TokCursor& cur) {
    while (cur.pos < cur.end) {
        const uint8_t k = cur.kind();
        if (k == TK_LPAREN) { cur.skip_balanced(TK_LPAREN, TK_RPAREN); continue; }
        if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); continue; }
        if (k == TK_LBRACK) { cur.skip_balanced(TK_LBRACK, TK_RBRACK); continue; }
        if (k == TK_COMMA || k == TK_RBRACE || k == TK_SEMI || k == TK_RPAREN || k == TK_EOF) return;
        cur.pos++;
    }
}
