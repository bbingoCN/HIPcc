#pragma once
// Finds the type of an expression from its tokens, for sizeof and typeof (C99 6.5). Nothing is
// evaluated and no code is made. Included by gpu_decl_pass.hpp.

struct ExprTyper {
    TokCursor                cur;
    TuEnv&                   env;
    const LocalTypedefTable* ltabs;
    bool                     failed; // not an expression, or one this can't tell the type of

    __device__ uint32_t fail() { failed = true; return TID_I32; }
    __device__ const TypeRec& type(uint32_t tid) const { return env.types[tid]; }
    __device__ uint32_t decay(uint32_t tid) { return ty_decay(env, tid); }
    __device__ uint32_t promote(uint32_t tid) { return ty_is_int(type(tid)) ? ty_int_promote(env, tid) : tid; }

    __device__ static bool is_assign(uint8_t k) { return k >= TK_ASSIGN && k <= TK_OR_ASSIGN; }

    __device__ static int binary_prec(uint8_t k) {
        switch (k) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT:           return 10;
            case TK_PLUS: case TK_MINUS:                            return 9;
            case TK_SHL: case TK_SHR:                               return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE:         return 7;
            case TK_EQ: case TK_NE:                                 return 6;
            case TK_AMP:                                            return 5;
            case TK_CARET:                                          return 4;
            case TK_PIPE:                                           return 3;
            case TK_LAND:                                           return 2;
            case TK_LOR:                                            return 1;
            default:                                                return 0;
        }
    }

    __device__ __noinline__ uint32_t comma(int depth) {
        uint32_t t = assignment(depth);
        while (!failed && cur.match(TK_COMMA)) t = decay(assignment(depth));
        return t;
    }

    __device__ __noinline__ uint32_t assignment(int depth) {
        const uint32_t t = ternary(depth + 1);
        if (!is_assign(cur.kind())) return t;
        cur.pos++;
        assignment(depth + 1);
        return t;
    }

    __device__ __noinline__ uint32_t ternary(int depth) {
        uint32_t t = binary(1, depth + 1);
        if (failed || !cur.match(TK_QUEST)) return t;
        const uint32_t s1 = cur.pos;
        if (cur.kind() != TK_COLON) t = comma(depth + 1);
        const uint32_t e1 = cur.pos;
        if (failed || !cur.match(TK_COLON)) return fail();
        const uint32_t s2 = cur.pos;
        const uint32_t a = decay(t), b = decay(ternary(depth + 1));
        if (failed) return a;
        const TypeRec& ta = type(a);
        const TypeRec& tb = type(b);
        if (ty_is_arith(ta) && ty_is_arith(tb)) return ty_usual_arith(env, a, b);
        if (ta.kind == TY_VOID || tb.kind == TY_VOID) return TID_VOID;
        if (ta.kind == TY_PTR && tb.kind != TY_PTR) return a;
        if (tb.kind == TY_PTR && ta.kind != TY_PTR) return b;
        if (ta.kind == TY_PTR) {
            const bool void_a = type(ta.base).kind == TY_VOID, void_b = type(tb.base).kind == TY_VOID;
            if (void_a && !void_b) return is_null_pointer_constant(cur, env, ltabs, s1, e1) ? b : a;
            if (void_b && !void_a) return is_null_pointer_constant(cur, env, ltabs, s2, cur.pos) ? a : b;
        }
        return a;
    }

    __device__ uint32_t combine(uint8_t op, uint32_t a, uint32_t b) {
        const TypeRec& ta = type(a);
        const TypeRec& tb = type(b);
        if (ta.kind == TY_VECTOR || ta.kind == TY_COMPLEX) return a;
        if (tb.kind == TY_VECTOR || tb.kind == TY_COMPLEX) return b;
        if (op == TK_LAND || op == TK_LOR || (op >= TK_LT && op <= TK_NE)) return TID_I32;
        if (op == TK_SHL || op == TK_SHR) return promote(a);
        if (ta.kind == TY_PTR || tb.kind == TY_PTR) {
            if (op == TK_MINUS && ta.kind == TY_PTR && tb.kind == TY_PTR) return TID_I64;
            return ta.kind == TY_PTR ? a : b;
        }
        return (ty_is_arith(ta) && ty_is_arith(tb)) ? ty_usual_arith(env, a, b) : fail();
    }

    __device__ __noinline__ uint32_t binary(int min_prec, int depth) {
        uint32_t l = unary(depth + 1);
        while (!failed) {
            const uint8_t op = cur.kind();
            const int prec = binary_prec(op);
            if (prec == 0 || prec < min_prec) break;
            cur.pos++;
            const uint32_t r = decay(binary(prec + 1, depth + 1));
            if (!failed) l = combine(op, decay(l), r);
        }
        return l;
    }

    __device__ bool type_name_follows() {
        return cur.kind() == TK_LPAREN && is_type_start(TokCursor{cur.ts, cur.pos + 1u, cur.end, cur.dscr}, env, ltabs);
    }

    __device__ __noinline__ uint32_t unary(int depth) {
        if (failed) return TID_I32;
        if (gpu_stack_low(env.stack_bytes)) { atomicOr(&env.overflow, 1u << TBL_STACK); return fail(); }
        const uint8_t k = cur.kind();
        switch (k) {
            case TK_EXTENSION: cur.pos++; return unary(depth + 1);
            case TK_PLUS: case TK_MINUS: case TK_TILDE: cur.pos++; return promote(decay(unary(depth + 1)));
            case TK_BANG: cur.pos++; unary(depth + 1); return TID_I32;
            case TK_INC: case TK_DEC: cur.pos++; return unary(depth + 1);
            case TK_STAR: {
                cur.pos++;
                const uint32_t t = decay(unary(depth + 1));
                return type(t).kind == TY_PTR ? type(t).base : fail();
            }
            case TK_AMP: cur.pos++; return tu_make_ptr(env, unary(depth + 1));
            case TK_LAND: cur.pos += 2; return TID_VOIDPTR; // &&label
            case TK_SIZEOF: case TK_ALIGNOF:
                cur.pos++;
                if (type_name_follows()) {
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    if (cur.kind() == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); postfix(TID_I32, depth + 1); }
                } else unary(depth + 1);
                return TID_U64;
            case TK_LPAREN:
                if (type_name_follows()) {
                    cur.pos++;
                    uint32_t t = parse_type_name(cur, env, depth + 1, ltabs);
                    if (!cur.match(TK_RPAREN)) return fail();
                    if (cur.kind() != TK_LBRACE) { unary(depth + 1); return t; }
                    if (type(t).kind == TY_ARRAY && !type(t).is_complete) {
                        const uint32_t n = count_init_array_len(cur, env, type(t).base, ltabs);
                        t = tu_make_array(env, type(t).base, n, true);
                    }
                    cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                    return postfix(t, depth + 1);
                }
                break;
            default: break;
        }
        const uint32_t t = primary(depth + 1);
        return postfix(t, depth + 1);
    }

    __device__ __noinline__ uint32_t postfix(uint32_t t, int depth) {
        while (!failed && cur.pos < cur.end) {
            const uint8_t k = cur.kind();
            if (k == TK_DOT || k == TK_ARROW) {
                cur.pos++;
                if (k == TK_ARROW) {
                    t = decay(t);
                    if (type(t).kind != TY_PTR) return fail();
                    t = type(t).base;
                }
                ensure_type_complete(env, cur.ts, t, cur.dscr, 0);
                FieldRec f{}; uint32_t ex = 0;
                if (cur.kind() != TK_IDENT || !tu_find_field(env, cur.src, t, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) return fail();
                cur.pos++;
                t = f.type_id;
                if (f.bit_width != 0 && f.bit_width <= 32) t = (f.bit_width == 32 && type(t).is_unsigned) ? TID_U32 : TID_I32; // C99 6.3.1.1p2
            } else if (k == TK_LBRACK) {
                cur.pos++;
                const uint32_t i = decay(comma(depth + 1));
                if (!cur.match(TK_RBRACK)) return fail();
                const uint32_t p = (type(t).kind == TY_VECTOR) ? t : decay(t);
                if (type(p).kind == TY_PTR || type(p).kind == TY_VECTOR) t = type(p).base;
                else if (type(i).kind == TY_PTR) t = type(i).base; // 2[array]
                else return fail();
            } else if (k == TK_LPAREN) {
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                if (type(t).kind == TY_PTR) t = type(t).base;
                if (type(t).kind != TY_FUNC) return fail();
                t = type(t).base;
            } else if (k == TK_INC || k == TK_DEC) {
                cur.pos++;
            } else break;
        }
        return t;
    }

    // Moves to the `,` or `)` behind an argument.
    __device__ void skip_arg() {
        while (cur.pos < cur.end) {
            const uint8_t k = cur.kind();
            if (k == TK_COMMA || k == TK_RPAREN) return;
            if (k == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else if (k == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
            else if (k == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else cur.pos++;
        }
    }
    __device__ uint32_t type_of_arg(uint32_t s, uint32_t e, int depth) {
        ExprTyper sub{TokCursor{cur.ts, s, e, cur.dscr}, env, ltabs, false};
        const uint32_t t = sub.assignment(depth + 1);
        return (sub.failed || sub.cur.pos != e) ? fail() : t;
    }

    __device__ void skip_to_semicolon() {
        while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_RBRACE) {
            const uint8_t k = cur.kind();
            if (k == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else if (k == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
            else if (k == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else cur.pos++;
        }
        cur.match(TK_SEMI);
    }
    __device__ __noinline__ void skip_statement() {
        if (gpu_stack_low(env.stack_bytes)) { atomicOr(&env.overflow, 1u << TBL_STACK); fail(); cur.pos = cur.end; return; }
        const uint8_t k = cur.kind();
        if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); return; }
        if (k == TK_IF || k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
            cur.pos++;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            skip_statement();
            if (k == TK_IF && cur.match(TK_ELSE)) skip_statement();
            return;
        }
        if (k == TK_DO) { cur.pos++; skip_statement(); } // up to the `while (...);`
        skip_to_semicolon();
    }

    // Declares the variables of a declaration, without their values.
    __device__ __noinline__ void declare(LocalNames& ln, int depth) {
        uint32_t base = UINT32_MAX;
        uint16_t fl = 0, al = 0;
        while (cur.kind() == TK_CONST || cur.kind() == TK_VOLATILE || cur.kind() == TK_REGISTER) cur.pos++;
        if (!cur.match(TK_AUTO_TYPE)) {
            const uint32_t from = cur.pos;
            base = parse_type_specifiers(cur, env, fl, al, depth + 1, ltabs);
            if ((fl & SF_TYPEDEF) || cur.pos == from) { fail(); return; }
        }
        while (!failed && cur.pos < cur.end && cur.kind() != TK_SEMI) {
            uint32_t name = cur.pos, t = base;
            if (base == UINT32_MAX) cur.pos++;
            else {
                name = UINT32_MAX;
                t = parse_declarator(cur, env, base, name, false, depth + 1, ltabs);
            }
            while (cur.kind() == TK_ASM || cur.kind() == TK_ATTRIBUTE) { cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN); }
            if (name == UINT32_MAX || cur.ts->d_kind[name] != TK_IDENT) { fail(); return; }
            // A variable can be used in its own initializer, but not to tell its type.
            if (base != UINT32_MAX) ln.add_var(cur, name, t);
            if (cur.match(TK_ASSIGN)) {
                if (base == UINT32_MAX) { t = decay(assignment(depth + 1)); ln.add_var(cur, name, t); }
                while (cur.pos < cur.end && cur.kind() != TK_COMMA && cur.kind() != TK_SEMI && cur.kind() != TK_RBRACE) {
                    if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    else if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                    else if (cur.kind() == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
                    else cur.pos++;
                }
            } else if (base == UINT32_MAX) { fail(); return; }
            if (!cur.match(TK_COMMA)) break;
        }
        cur.match(TK_SEMI);
    }

    // `{ ... }` of a statement expression: it has the type of its last statement. Its variables are added
    // to those of the function, for as long as this takes.
    __device__ __noinline__ uint32_t statement_expr(int depth) {
        LocalNames* ln = LocalNames::of(cur);
        if (!ln || gpu_stack_low(env.stack_bytes)) { if (ln) atomicOr(&env.overflow, 1u << TBL_STACK); return fail(); }
        const uint32_t vars = *ln->num_locals, tags = ln->num_tags, block = ln->block_tags;
        const LocalTypedefTable* const outer = ltabs;
        const LocalTypedefTable own = ln->table();
        ln->block_tags = ln->num_tags;
        ltabs = &own;
        uint32_t t = TID_VOID;
        cur.pos++;
        while (!failed && cur.pos < cur.end && cur.kind() != TK_RBRACE) {
            const uint8_t k = cur.kind();
            if (cur.match(TK_SEMI)) continue;
            t = TID_VOID;
            if (k == TK_IDENT && cur.kind(1) == TK_COLON) { cur.pos += 2; continue; } // a label
            if (k == TK_AUTO_TYPE || k == TK_REGISTER || k == TK_STATIC || k == TK_EXTERN || is_type_start(cur, env, ltabs)) { declare(*ln, depth); continue; }
            const uint32_t from = cur.pos;
            skip_statement();
            if (cur.pos == from) { fail(); break; }
            if (cur.kind() != TK_RBRACE || cur.kinds[cur.pos - 1u] != TK_SEMI) continue;
            const uint8_t starts[] = {TK_IF, TK_WHILE, TK_FOR, TK_SWITCH, TK_DO, TK_RETURN, TK_GOTO, TK_BREAK, TK_CONTINUE, TK_ASM, TK_CASE, TK_DEFAULT, TK_STATIC_ASSERT};
            bool is_expr = true;
            for (uint8_t x : starts) is_expr = is_expr && k != x;
            if (!is_expr) continue;
            const uint32_t after = cur.pos;
            cur.pos = from;
            t = decay(comma(depth + 1));
            if (cur.pos + 1u != after) fail();
            cur.pos = after;
        }
        if (!failed && !cur.match(TK_RBRACE)) fail();
        ln->drop_vars(vars);
        ln->num_tags = tags;
        ln->block_tags = block;
        ltabs = outer;
        return t;
    }

    // The argument of __builtin_choose_expr or _Generic that counts, from s to e. The cursor moves past it all.
    __device__ __noinline__ bool chosen_arg(int depth, uint32_t& s, uint32_t& e) {
        const bool is_generic = cur.kind() == TK_GENERIC;
        cur.pos++;
        s = e = UINT32_MAX;
        if (!cur.match(TK_LPAREN)) return false;
        if (!is_generic) {
            const int64_t c = eval_const_expr_lt(cur, env, ltabs, depth + 1);
            if (!cur.match(TK_COMMA)) return false;
            const uint32_t s1 = cur.pos; skip_arg(); const uint32_t e1 = cur.pos;
            if (!cur.match(TK_COMMA)) return false;
            const uint32_t s2 = cur.pos; skip_arg(); const uint32_t e2 = cur.pos;
            cur.match(TK_RPAREN);
            s = c ? s1 : s2;
            e = c ? e1 : e2;
            return true;
        }
        const uint32_t control = decay(assignment(depth + 1));
        bool exact = false;
        while (!failed && cur.match(TK_COMMA)) {
            const bool is_default = cur.match(TK_DEFAULT);
            const uint32_t t = is_default ? TID_VOID : parse_type_name(cur, env, depth + 1, ltabs);
            if (!cur.match(TK_COLON)) return false;
            const uint32_t from = cur.pos;
            skip_arg();
            if (exact || (is_default ? s != UINT32_MAX : !ty_are_compatible(env, control, t))) continue;
            s = from; e = cur.pos; exact = !is_default;
        }
        cur.match(TK_RPAREN);
        return !failed && s != UINT32_MAX;
    }
    __device__ uint32_t choice(int depth) {
        uint32_t s, e;
        return chosen_arg(depth, s, e) ? type_of_arg(s, e, depth) : fail();
    }

    // The type of a function is parsed when it is first needed. Initializers that name the same function are
    // compiled at the same time, so another core may have done that just now.
    __device__ __noinline__ uint32_t function_type(uint32_t sid, int depth) {
        const volatile uint32_t* tid = &env.syms[sid].type_id;
        const uint32_t t = *tid;
        if (t == UINT32_MAX) { parse_deferred_func(env, cur, sid, depth); return *tid; }
        if (!env.single_threaded) __threadfence();
        return t;
    }

    __device__ uint32_t builtin(uint32_t result) {
        cur.pos++;
        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        return result;
    }

    __device__ __noinline__ uint32_t primary(int depth) {
        const uint8_t k = cur.kind();
        switch (k) {
            case TK_INT: {
                static constexpr uint32_t types[4] = {TID_I32, TID_U32, TID_I64, TID_U64};
                const uint32_t t = types[ConstEval::ce_int_lit_ct(cur.tok_val(), cur.tok_flags()) & 3u];
                cur.pos++;
                return t;
            }
            case TK_FLOAT: {
                const uint16_t fl = cur.tok_flags();
                cur.pos++;
                return (fl & TF_FLOAT32) ? TID_F32 : (fl & TF_LDOUBLE) ? TID_F80 : TID_F64;
            }
            case TK_CHAR: {
                const uint32_t t = (cur.tok_flags() & TF_WIDE) ? str_elem_tid(cur) : TID_I32;
                cur.pos++;
                return t;
            }
            case TK_STR: {
                const uint32_t elem = str_elem_tid(cur);
                const uint32_t n = for_each_str_char(cur, type(elem).size, [](uint32_t, uint32_t) {});
                return tu_make_array(env, elem, n + 1u, true);
            }
            case TK_IDENT: {
                const uint32_t p = cur.pos++;
                const uint64_t h = cur.vals[p];
                const char* name = cur.src + cur.offs[p];
                const uint32_t len = cur.lens[p];
                if (ltabs) {
                    const int32_t li = ltabs->find_local_var(cur.src, h, name, len);
                    if (li >= 0) return ltabs->locals[li].kind == 2 ? fail() : ltabs->locals[li].type_id;
                }
                const int32_t sid = tu_find_sym(env, cur.src, env.sym_hash, h, name, len);
                if (sid < 0 || env.syms[sid].kind == SYM_TYPEDEF) return fail();
                const uint32_t t = env.syms[sid].kind == SYM_FUNC ? function_type((uint32_t)sid, depth) : env.syms[sid].type_id;
                return t < env.max_types ? t : fail();
            }
            case TK_LPAREN: {
                if (cur.kind(1) == TK_LBRACE) {
                    cur.pos++;
                    const uint32_t t = statement_expr(depth + 1);
                    return cur.match(TK_RPAREN) ? t : fail();
                }
                cur.pos++;
                const uint32_t t = comma(depth + 1);
                return cur.match(TK_RPAREN) ? t : fail();
            }
            case TK_GENERIC: case TK_BUILTIN_CHOOSE_EXPR: return choice(depth);
            case TK_BUILTIN_EXPECT: case TK_BUILTIN_EXTRACT_RET: return builtin(TID_I64);
            case TK_BUILTIN_OFFSETOF: case TK_BUILTIN_OBJ_SIZE: case TK_BUILTIN_STRLEN: case TK_BUILTIN_BSWAP64: return builtin(TID_U64);
            case TK_BUILTIN_BSWAP32:     return builtin(TID_U32);
            case TK_BUILTIN_BSWAP16:     return builtin(TID_U16);
            case TK_BUILTIN_CONSTANT_P: case TK_BUILTIN_TYPES_COMPAT: case TK_BUILTIN_CLZ: case TK_BUILTIN_CLZLL: case TK_BUILTIN_CTZ:
            case TK_BUILTIN_CTZLL: case TK_BUILTIN_POPCOUNT: case TK_BUILTIN_POPCOUNTLL: case TK_BUILTIN_FFS: case TK_BUILTIN_FFSLL:
            case TK_BUILTIN_MEMCMP:      return builtin(TID_I32);
            case TK_BUILTIN_ADD_OVF: case TK_BUILTIN_SUB_OVF: case TK_BUILTIN_MUL_OVF: return builtin(TID_BOOL);
            case TK_BUILTIN_RET_ADDR: case TK_BUILTIN_FRAME_ADDR: case TK_BUILTIN_MEMCPY: case TK_BUILTIN_MEMSET: case TK_BUILTIN_MEMMOVE:
            case TK_BUILTIN_ALLOCA:      return builtin(TID_VOIDPTR);
            case TK_BUILTIN_VA_ARG: {
                cur.pos++;
                if (!cur.match(TK_LPAREN)) return fail();
                skip_arg();
                if (!cur.match(TK_COMMA)) return fail();
                const uint32_t t = parse_type_name(cur, env, depth + 1, ltabs);
                return cur.match(TK_RPAREN) ? t : fail();
            }
            default: return fail();
        }
    }
};

static __device__ __noinline__ uint32_t type_of_unary(TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, int depth) {
    ExprTyper ty{cur, env, ltabs, false};
    const uint32_t t = ty.unary(depth + 1);
    cur.pos = ty.cur.pos;
    return ty.failed ? UINT32_MAX : t;
}

// Type of the operand of sizeof or typeof at the cursor, up to its end: a type name or an expression.
// UINT32_MAX if it can't be told.
static __device__ __noinline__ uint32_t resolve_expr_type_id(TokCursor tc, TuEnv& env, const LocalTypedefTable* ltabs, int depth) {
    if (is_type_start(tc, env, ltabs)) {
        TokCursor name = tc;
        const uint32_t t = parse_type_name(name, env, depth + 1, ltabs);
        if (name.pos == name.end) return t;
    }
    ExprTyper ty{tc, env, ltabs, false};
    const uint32_t t = ty.comma(depth + 1);
    return (ty.failed || ty.cur.pos != ty.cur.end) ? UINT32_MAX : t;
}
