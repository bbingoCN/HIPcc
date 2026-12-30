// Part of FuncCompilerT (gpu_func_codegen.cuh includes this inside the class): operations on
// __attribute__((vector_size(n))) types. A vector's value is its address in RAX. Where SSE2 has an
// instruction it is used on 16 bytes at a time, else the elements are computed one by one.

    __device__ __noinline__ void emit_vector_cast(uint32_t from_tid, uint32_t to_tid) { // keeps the bits
        const TypeRec& f = ty(from_tid);
        const TypeRec& t = ty(to_tid);
        const bool f_mem = ty_is_agg(f), t_mem = ty_is_agg(t);
        if (f.size != t.size || ty_is_float(f) || ty_is_float(t) || ty_is_record(f) || ty_is_record(t) || t.kind == TY_ARRAY || f.kind == TY_VOID) { set_err(ERR_VECTOR); return; }
        if (f_mem && !t_mem) emit_load(to_tid, RAX, 0);
        else if (!f_mem) {
            const int32_t s = alloc_stack(8, 8);
            a.mov_mr64(RBP, s, RAX);
            a.lea(RAX, RBP, s, 8);
        }
    }

    // Address of a vector whose elements all have the value in RAX or XMM0.
    __device__ __noinline__ void emit_splat(uint32_t from_tid, uint32_t vec_tid) {
        const TypeRec& v = ty(vec_tid);
        const uint32_t et = v.base, esz = ty(et).size;
        if (!ty_is_arith(ty(from_tid))) { set_err(ERR_VECTOR); return; }
        emit_cast(from_tid, et);
        const int32_t s = alloc_stack(v.size, v.align);
        for (uint32_t i = 0; i < v.array_len; i++) emit_store(et, RBP, s + (int32_t)(i * esz));
        a.lea(RAX, RBP, s, v.size);
    }

    // Integer type with the size of tid's elements
    __device__ __forceinline__ uint32_t int_of_size(uint32_t size, bool is_unsigned) const {
        return size == 1 ? (is_unsigned ? TID_U8 : TID_I8) : size == 2 ? (is_unsigned ? TID_U16 : TID_I16) :
               size == 4 ? (is_unsigned ? TID_U32 : TID_I32) : (is_unsigned ? TID_U64 : TID_I64);
    }

    struct PackedOp { uint8_t pfx, op; int8_t imm; bool swap, invert, ok; };
    __device__ __noinline__ PackedOp packed_op(uint8_t op, const TypeRec& et) const {
        const PackedOp none = {0, 0, -1, false, false, false};
        if (ty_is_float(et)) {
            const uint8_t p = et.kind == TY_F32 ? 0 : 0x66;
            switch (op) {
                case TK_PLUS:  return {p, 0x58, -1, false, false, true};
                case TK_MINUS: return {p, 0x5C, -1, false, false, true};
                case TK_STAR:  return {p, 0x59, -1, false, false, true};
                case TK_SLASH: return {p, 0x5E, -1, false, false, true};
                case TK_EQ:    return {p, 0xC2, 0, false, false, true};
                case TK_LT:    return {p, 0xC2, 1, false, false, true};
                case TK_LE:    return {p, 0xC2, 2, false, false, true};
                case TK_NE:    return {p, 0xC2, 4, false, false, true};
                case TK_GT:    return {p, 0xC2, 1, true, false, true};
                case TK_GE:    return {p, 0xC2, 2, true, false, true};
                default:       return none;
            }
        }
        const uint32_t z = et.size == 1 ? 0u : et.size == 2 ? 1u : et.size == 4 ? 2u : 3u;
        static constexpr uint8_t ADD[4] = {0xFC, 0xFD, 0xFE, 0xD4}, SUB[4] = {0xF8, 0xF9, 0xFA, 0xFB};
        const bool cmp_ok = z < 3u, order_ok = cmp_ok && !et.is_unsigned;
        switch (op) {
            case TK_PLUS:  return {0x66, ADD[z], -1, false, false, true};
            case TK_MINUS: return {0x66, SUB[z], -1, false, false, true};
            case TK_STAR:  return {0x66, 0xD5, -1, false, false, z == 1u};
            case TK_AMP:   return {0x66, 0xDB, -1, false, false, true};
            case TK_PIPE:  return {0x66, 0xEB, -1, false, false, true};
            case TK_CARET: return {0x66, 0xEF, -1, false, false, true};
            case TK_EQ:    return {0x66, (uint8_t)(0x74 + z), -1, false, false, cmp_ok};
            case TK_NE:    return {0x66, (uint8_t)(0x74 + z), -1, false, true, cmp_ok};
            case TK_GT:    return {0x66, (uint8_t)(0x64 + z), -1, false, false, order_ok};
            case TK_LT:    return {0x66, (uint8_t)(0x64 + z), -1, true, false, order_ok};
            case TK_LE:    return {0x66, (uint8_t)(0x64 + z), -1, false, true, order_ok};
            case TK_GE:    return {0x66, (uint8_t)(0x64 + z), -1, true, true, order_ok};
            default:       return none;
        }
    }

    // Left operand in RCX or XMM1, right one in RAX or XMM0, as in emit_binary_op().
    __device__ __noinline__ uint32_t emit_vector_binop(uint8_t op, uint32_t ltid, uint32_t rtid) {
        const bool l_vec = ty(ltid).kind == TY_VECTOR, r_vec = ty(rtid).kind == TY_VECTOR;
        const uint32_t vt = l_vec ? ltid : rtid;
        const TypeRec v = ty(vt);
        const uint32_t et = v.base;
        const TypeRec& e = ty(et);
        const int32_t ls = alloc_stack(8, 8), rs = alloc_stack(8, 8);
        const bool cmp = op >= TK_LT && op <= TK_NE;
        if ((l_vec && r_vec && (ty(rtid).size != v.size || ty(ty(rtid).base).size != e.size || ty_is_float(ty(ty(rtid).base)) != ty_is_float(e))) ||
            op == TK_LAND || op == TK_LOR) { set_err(ERR_VECTOR); return vt; }
        if (l_vec) {
            a.mov_mr64(RBP, ls, RCX);
            if (!r_vec) emit_splat(rtid, vt);
            a.mov_mr64(RBP, rs, RAX);
        } else {
            a.mov_mr64(RBP, rs, RAX);
            if (ty_is_float(ty(ltid))) a.movsd_rr(XMM0, XMM1); else a.mov_rr64(RAX, RCX);
            emit_splat(ltid, vt);
            a.mov_mr64(RBP, ls, RAX);
        }
        const uint32_t res_tid = cmp ? tu_make_group(*env, TY_VECTOR, int_of_size(e.size, false), v.array_len) : vt;
        const int32_t res = alloc_stack(v.size, v.align);
        const PackedOp p = packed_op(op, e);
        if (p.ok && (v.size >= 16u || (v.size == 8u && !ty_is_float(e)))) {
            a.mov_rm64(R10, RBP, p.swap ? rs : ls);
            a.mov_rm64(RAX, RBP, p.swap ? ls : rs);
            a.lea(RDX, RBP, res, v.size);
            for (uint32_t off = 0; off < v.size; off += 16u) {
                if (v.size == 8u) { a.movsd_xm(XMM0, R10, 0); a.movsd_xm(XMM1, RAX, 0); }
                else { emit_op_rm(0, false, 0x0F10, XMM0, R10, (int32_t)off); emit_op_rm(0, false, 0x0F10, XMM1, RAX, (int32_t)off); }
                emit_op_rr(p.pfx, false, 0x0F00u | p.op, XMM0, XMM1, p.imm);
                if (p.invert) {
                    emit_op_rr(0x66, false, 0x0F76, XMM1, XMM1); // all ones
                    a.pxor_xx(XMM0, XMM1);
                }
                if (v.size == 8u) a.movsd_mx(RDX, 0, XMM0); else emit_op_rm(0, false, 0x0F11, XMM0, RDX, (int32_t)off);
            }
        } else {
            for (uint32_t i = 0; i < v.array_len; i++) {
                const int32_t off = (int32_t)(i * e.size);
                a.mov_rm64(RAX, RBP, ls);
                emit_load(et, RAX, off);
                if (ty_is_float(e)) a.movsd_rr(XMM1, XMM0); else a.mov_rr64(RCX, RAX);
                a.mov_rm64(RAX, RBP, rs);
                emit_load(et, RAX, off);
                const uint32_t rt = emit_binary_op(op, et, et);
                if (cmp) { a.neg64(RAX); emit_store(ty(res_tid).base, RBP, res + off); }
                else { emit_cast(rt, et); emit_store(et, RBP, res + off); }
            }
        }
        a.lea(RAX, RBP, res, v.size);
        return res_tid;
    }

    __device__ __noinline__ ExprVal emit_vector_unary(uint8_t op, uint32_t tid) {
        const TypeRec v = ty(tid);
        const TypeRec& e = ty(v.base);
        if (op == TK_TILDE && ty_is_float(e)) set_err(ERR_VECTOR);
        const int32_t res = alloc_stack(v.size, v.align);
        a.mov_rr64(R10, RAX);
        const uint32_t it = int_of_size(e.size, true);
        if (op == TK_MINUS && ty_is_float(e)) a.mov_ri64(RCX, e.size == 4 ? 0x80000000ULL : 1ULL << 63);
        for (uint32_t i = 0; i < v.array_len; i++) {
            const int32_t off = (int32_t)(i * e.size);
            emit_load(it, R10, off);
            if (op == TK_TILDE) a.not64(RAX);
            else if (ty_is_float(e)) a.xor_rr64(RAX, RCX);
            else a.neg64(RAX);
            emit_store(it, RBP, res + off);
        }
        a.lea(RAX, RBP, res, v.size);
        return {tid, false, 0, 0};
    }

    // ---- __builtin_ia32_*: one SSE or SSE2 instruction each ----
    // `form`: 2 = op(a, b), 1 = op(a), 'i' = op(a, count or selector), 'j' = op(a, b, selector), 'm' = int op(a),
    // 'l' = load(p), 's' = store(p, a), 'x' = op(a, b) with `extra` as the immediate byte.
    // Names of integer operations end in 128, the ones without it work on 8 bytes (MMX).
    struct Ia32Op { const char* name; char form, elem; uint8_t pfx; uint16_t op; int16_t extra; };
    __device__ static const Ia32Op* ia32_ops(uint32_t& n) {
        static constexpr Ia32Op T[] = {
            {"paddb", 2, 'b', 0x66, 0x0FFC, -1}, {"paddw", 2, 'w', 0x66, 0x0FFD, -1}, {"paddd", 2, 'd', 0x66, 0x0FFE, -1}, {"paddq", 2, 'q', 0x66, 0x0FD4, -1},
            {"psubb", 2, 'b', 0x66, 0x0FF8, -1}, {"psubw", 2, 'w', 0x66, 0x0FF9, -1}, {"psubd", 2, 'd', 0x66, 0x0FFA, -1}, {"psubq", 2, 'q', 0x66, 0x0FFB, -1},
            {"paddsb", 2, 'b', 0x66, 0x0FEC, -1}, {"paddsw", 2, 'w', 0x66, 0x0FED, -1}, {"paddusb", 2, 'b', 0x66, 0x0FDC, -1}, {"paddusw", 2, 'w', 0x66, 0x0FDD, -1},
            {"psubsb", 2, 'b', 0x66, 0x0FE8, -1}, {"psubsw", 2, 'w', 0x66, 0x0FE9, -1}, {"psubusb", 2, 'b', 0x66, 0x0FD8, -1}, {"psubusw", 2, 'w', 0x66, 0x0FD9, -1},
            {"pmullw", 2, 'w', 0x66, 0x0FD5, -1}, {"pmulhw", 2, 'w', 0x66, 0x0FE5, -1}, {"pmulhuw", 2, 'w', 0x66, 0x0FE4, -1}, {"pmuludq", 2, 'q', 0x66, 0x0FF4, -1}, {"pmaddwd", 2, 'd', 0x66, 0x0FF5, -1},
            {"pavgb", 2, 'b', 0x66, 0x0FE0, -1}, {"pavgw", 2, 'w', 0x66, 0x0FE3, -1}, {"psadbw", 2, 'q', 0x66, 0x0FF6, -1},
            {"pmaxub", 2, 'b', 0x66, 0x0FDE, -1}, {"pmaxsw", 2, 'w', 0x66, 0x0FEE, -1}, {"pminub", 2, 'b', 0x66, 0x0FDA, -1}, {"pminsw", 2, 'w', 0x66, 0x0FEA, -1},
            {"pcmpeqb", 2, 'b', 0x66, 0x0F74, -1}, {"pcmpeqw", 2, 'w', 0x66, 0x0F75, -1}, {"pcmpeqd", 2, 'd', 0x66, 0x0F76, -1},
            {"pcmpgtb", 2, 'b', 0x66, 0x0F64, -1}, {"pcmpgtw", 2, 'w', 0x66, 0x0F65, -1}, {"pcmpgtd", 2, 'd', 0x66, 0x0F66, -1},
            {"pand", 2, 'q', 0x66, 0x0FDB, -1}, {"pandn", 2, 'q', 0x66, 0x0FDF, -1}, {"por", 2, 'q', 0x66, 0x0FEB, -1}, {"pxor", 2, 'q', 0x66, 0x0FEF, -1},
            {"pmovmskb", 'm', 'b', 0x66, 0x0FD7, -1}, {"movmskps", 'm', 'f', 0, 0x0F50, -1}, {"movmskpd", 'm', 'D', 0x66, 0x0F50, -1},
            {"packsswb128", 2, 'b', 0x66, 0x0F63, -1}, {"packssdw128", 2, 'w', 0x66, 0x0F6B, -1}, {"packuswb128", 2, 'b', 0x66, 0x0F67, -1},
            {"punpcklbw128", 2, 'b', 0x66, 0x0F60, -1}, {"punpcklwd128", 2, 'w', 0x66, 0x0F61, -1}, {"punpckldq128", 2, 'd', 0x66, 0x0F62, -1}, {"punpcklqdq128", 2, 'q', 0x66, 0x0F6C, -1},
            {"punpckhbw128", 2, 'b', 0x66, 0x0F68, -1}, {"punpckhwd128", 2, 'w', 0x66, 0x0F69, -1}, {"punpckhdq128", 2, 'd', 0x66, 0x0F6A, -1}, {"punpckhqdq128", 2, 'q', 0x66, 0x0F6D, -1},
            {"psllwi128", 'i', 'w', 0x66, 0x0F71, 6}, {"pslldi128", 'i', 'd', 0x66, 0x0F72, 6}, {"psllqi128", 'i', 'q', 0x66, 0x0F73, 6}, {"psrlwi128", 'i', 'w', 0x66, 0x0F71, 2}, {"psrldi128", 'i', 'd', 0x66, 0x0F72, 2},
            {"psrlqi128", 'i', 'q', 0x66, 0x0F73, 2}, {"psrawi128", 'i', 'w', 0x66, 0x0F71, 4}, {"psradi128", 'i', 'd', 0x66, 0x0F72, 4}, {"pslldqi128", 'i', 'q', 0x66, 0x0F73, 7}, {"psrldqi128", 'i', 'q', 0x66, 0x0F73, 3},
            {"pshufd", 'i', 'd', 0x66, 0x0F70, -1}, {"pshuflw", 'i', 'w', 0xF2, 0x0F70, -1}, {"pshufhw", 'i', 'w', 0xF3, 0x0F70, -1}, {"shufps", 'j', 'f', 0, 0x0FC6, -1}, {"shufpd", 'j', 'D', 0x66, 0x0FC6, -1},
            {"loaddqu", 'l', 'b', 0xF3, 0x0F6F, -1}, {"loadups", 'l', 'f', 0, 0x0F10, -1}, {"loadupd", 'l', 'D', 0x66, 0x0F10, -1}, {"lddqu", 'l', 'b', 0xF3, 0x0F6F, -1},
            {"storedqu", 's', 'b', 0xF3, 0x0F7F, -1}, {"storeups", 's', 'f', 0, 0x0F11, -1}, {"storeupd", 's', 'D', 0x66, 0x0F11, -1},
            {"movntps", 's', 'f', 0, 0x0F2B, -1}, {"movntpd", 's', 'D', 0x66, 0x0F2B, -1}, {"movntdq", 's', 'q', 0x66, 0x0FE7, -1},
            {"addps", 2, 'f', 0, 0x0F58, -1}, {"subps", 2, 'f', 0, 0x0F5C, -1}, {"mulps", 2, 'f', 0, 0x0F59, -1}, {"divps", 2, 'f', 0, 0x0F5E, -1}, {"minps", 2, 'f', 0, 0x0F5D, -1}, {"maxps", 2, 'f', 0, 0x0F5F, -1},
            {"addss", 2, 'f', 0xF3, 0x0F58, -1}, {"subss", 2, 'f', 0xF3, 0x0F5C, -1}, {"mulss", 2, 'f', 0xF3, 0x0F59, -1}, {"divss", 2, 'f', 0xF3, 0x0F5E, -1}, {"minss", 2, 'f', 0xF3, 0x0F5D, -1}, {"maxss", 2, 'f', 0xF3, 0x0F5F, -1},
            {"addpd", 2, 'D', 0x66, 0x0F58, -1}, {"subpd", 2, 'D', 0x66, 0x0F5C, -1}, {"mulpd", 2, 'D', 0x66, 0x0F59, -1}, {"divpd", 2, 'D', 0x66, 0x0F5E, -1}, {"minpd", 2, 'D', 0x66, 0x0F5D, -1}, {"maxpd", 2, 'D', 0x66, 0x0F5F, -1},
            {"addsd", 2, 'D', 0xF2, 0x0F58, -1}, {"subsd", 2, 'D', 0xF2, 0x0F5C, -1}, {"mulsd", 2, 'D', 0xF2, 0x0F59, -1}, {"divsd", 2, 'D', 0xF2, 0x0F5E, -1}, {"minsd", 2, 'D', 0xF2, 0x0F5D, -1}, {"maxsd", 2, 'D', 0xF2, 0x0F5F, -1},
            {"andps", 2, 'f', 0, 0x0F54, -1}, {"andnps", 2, 'f', 0, 0x0F55, -1}, {"orps", 2, 'f', 0, 0x0F56, -1}, {"xorps", 2, 'f', 0, 0x0F57, -1}, {"andpd", 2, 'D', 0x66, 0x0F54, -1}, {"andnpd", 2, 'D', 0x66, 0x0F55, -1}, {"orpd", 2, 'D', 0x66, 0x0F56, -1}, {"xorpd", 2, 'D', 0x66, 0x0F57, -1},
            {"unpcklps", 2, 'f', 0, 0x0F14, -1}, {"unpckhps", 2, 'f', 0, 0x0F15, -1}, {"unpcklpd", 2, 'D', 0x66, 0x0F14, -1}, {"unpckhpd", 2, 'D', 0x66, 0x0F15, -1}, {"movhlps", 2, 'f', 0, 0x0F12, -1}, {"movlhps", 2, 'f', 0, 0x0F16, -1}, {"movss", 2, 'f', 0xF3, 0x0F10, -1}, {"movsd", 2, 'D', 0xF2, 0x0F10, -1},
            {"sqrtps", 1, 'f', 0, 0x0F51, -1}, {"sqrtpd", 1, 'D', 0x66, 0x0F51, -1}, {"rcpps", 1, 'f', 0, 0x0F53, -1}, {"rsqrtps", 1, 'f', 0, 0x0F52, -1},
            {"cvtdq2ps", 1, 'f', 0, 0x0F5B, -1}, {"cvtps2dq", 1, 'd', 0x66, 0x0F5B, -1}, {"cvttps2dq", 1, 'd', 0xF3, 0x0F5B, -1}, {"cvtdq2pd", 1, 'D', 0xF3, 0x0FE6, -1}, {"cvtpd2dq", 1, 'd', 0xF2, 0x0FE6, -1}, {"cvttpd2dq", 1, 'd', 0x66, 0x0FE6, -1}, {"cvtps2pd", 1, 'D', 0, 0x0F5A, -1}, {"cvtpd2ps", 1, 'f', 0x66, 0x0F5A, -1},
            {"cmpeqps", 'x', 'f', 0, 0x0FC2, 0}, {"cmpltps", 'x', 'f', 0, 0x0FC2, 1}, {"cmpleps", 'x', 'f', 0, 0x0FC2, 2}, {"cmpunordps", 'x', 'f', 0, 0x0FC2, 3}, {"cmpneqps", 'x', 'f', 0, 0x0FC2, 4}, {"cmpnltps", 'x', 'f', 0, 0x0FC2, 5}, {"cmpnleps", 'x', 'f', 0, 0x0FC2, 6}, {"cmpordps", 'x', 'f', 0, 0x0FC2, 7},
            {"cmpeqpd", 'x', 'D', 0x66, 0x0FC2, 0}, {"cmpltpd", 'x', 'D', 0x66, 0x0FC2, 1}, {"cmplepd", 'x', 'D', 0x66, 0x0FC2, 2}, {"cmpunordpd", 'x', 'D', 0x66, 0x0FC2, 3}, {"cmpneqpd", 'x', 'D', 0x66, 0x0FC2, 4}, {"cmpnltpd", 'x', 'D', 0x66, 0x0FC2, 5}, {"cmpnlepd", 'x', 'D', 0x66, 0x0FC2, 6}, {"cmpordpd", 'x', 'D', 0x66, 0x0FC2, 7},
        };
        n = sizeof(T) / sizeof(T[0]);
        return T;
    }
    // `nm` is the part after `__builtin_ia32_`; the cursor is after the `(`.
    __device__ __noinline__ bool gen_ia32_builtin(const char* nm, uint32_t nl, int depth, ExprVal& out) {
        uint32_t n = 0;
        const Ia32Op* t = ia32_ops(n);
        const Ia32Op* hit = nullptr;
        bool mmx = false;
        for (uint32_t i = 0; i < n && !hit; i++) {
            const uint32_t l = dev_strlen(t[i].name);
            if (nl < l || !dev_streq(nm, l, t[i].name, l)) continue;
            const bool integer = t[i].name[0] == 'p' && t[i].name[l - 1u] != '8' && (t[i].form == 2 || t[i].form == 'm'); // has both sizes
            if (nl == l) { hit = &t[i]; mmx = integer; }
            else if (integer && nl == l + 3u && nm[l] == '1' && nm[l + 1u] == '2' && nm[l + 2u] == '8') hit = &t[i];
        }
        if (!hit) return false;
        const uint32_t size = mmx ? 8u : 16u;
        const uint32_t et = hit->elem == 'b' ? TID_I8 : hit->elem == 'w' ? TID_I16 : hit->elem == 'd' ? TID_I32 : hit->elem == 'q' ? TID_I64 : hit->elem == 'f' ? TID_F32 : TID_F64;
        const uint32_t vt = tu_make_group(*env, TY_VECTOR, et, size / ty(et).size);
        auto arg = [&]() -> int32_t { // the address of a vector operand, in a slot
            const uint32_t at = gen_arg_as(UINT32_MAX, depth);
            if (ty(at).kind != TY_VECTOR || ty(at).size != size) set_err(ERR_OPERANDS);
            const int32_t s = alloc_stack(8, 8);
            a.mov_mr64(RBP, s, RAX);
            return s;
        };
        auto get = [&](uint8_t x, int32_t s) { // an 8-byte operand leaves the upper half 0
            a.mov_rm64(RAX, RBP, s);
            if (mmx) a.movsd_xm(x, RAX, 0); else emit_op_rm(0, false, 0x0F10, x, RAX, 0);
        };
        auto imm = [&]() -> int {
            const LocalTypedefTable lt = get_ltabs();
            int64_t c = 0;
            if (!tu_known_constant(cur, *env, &lt, TK_RPAREN, c) || c < 0 || c > 255) set_err(ERR_BUILTIN);
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_SEMI) {
                if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN); else cur.pos++;
            }
            return (int)(c & 255);
        };
        out = {vt, false, 0, 0};
        const char form = hit->form;
        if (form == 'l') {
            gen_arg_as(TID_VOIDPTR, depth);
            close_args();
            emit_op_rm(hit->pfx, false, hit->op, XMM0, RAX, 0);
        } else if (form == 's') {
            gen_arg_as(TID_VOIDPTR, depth);
            const int32_t p = keep_value(TID_VOIDPTR), v = arg();
            close_args();
            get(XMM0, v);
            a.mov_rm64(RAX, RBP, p);
            emit_op_rm(hit->pfx, false, hit->op, XMM0, RAX, 0);
            out.type_id = TID_VOID;
            return true;
        } else if (form == 'm') {
            const int32_t v = arg();
            close_args();
            get(XMM0, v);
            emit_op_rr(hit->pfx, false, hit->op, RAX, XMM0);
            out.type_id = TID_I32;
            return true;
        } else if (form == 'i') {
            const int32_t v = arg();
            int c = imm();
            close_args();
            get(XMM0, v);
            if (hit->op == 0x0F73 && (hit->extra == 7 || hit->extra == 3)) c /= 8; // these count bits
            if (hit->extra >= 0) emit_op_rr(hit->pfx, false, hit->op, (uint8_t)hit->extra, XMM0, c);
            else emit_op_rr(hit->pfx, false, hit->op, XMM0, XMM0, c);
        } else {
            const int32_t x = arg(), y = (form == 1) ? 0 : arg();
            const int c = (form == 'j') ? imm() : (form == 'x') ? hit->extra : -1;
            close_args();
            get(XMM0, x);
            if (form == 1) emit_op_rr(hit->pfx, false, hit->op, XMM0, XMM0);
            else { get(XMM1, y); emit_op_rr(hit->pfx, false, hit->op, XMM0, XMM1, c); }
        }
        const int32_t res = alloc_stack(16, 16);
        a.lea(RAX, RBP, res, 16);
        if (mmx) a.movsd_mx(RAX, 0, XMM0); else emit_op_rm(0, false, 0x0F11, XMM0, RAX, 0);
        return true;
    }

    // `nm` is what follows `__builtin_`; the cursor is after the `(`.
    __device__ __noinline__ bool gen_vector_builtin(uint64_t h, const char* nm, uint32_t nl, int depth, ExprVal& out) {
        if (h == bh("__builtin_convertvector")) {
            const uint32_t from = gen_arg_as(UINT32_MAX, depth);
            const int32_t src = keep_value(TID_U64);
            const LocalTypedefTable lt = get_ltabs();
            const uint32_t to = parse_type_name(cur, *env, 0, &lt);
            close_args();
            out = {to, false, 0, 0};
            const TypeRec v = ty(from), w = ty(to);
            if (v.kind != TY_VECTOR || w.kind != TY_VECTOR || v.array_len != w.array_len) { set_err(ERR_VECTOR); return true; }
            const int32_t res = alloc_stack(w.size, w.align);
            for (uint32_t i = 0; i < v.array_len; i++) {
                a.mov_rm64(RAX, RBP, src);
                emit_load(v.base, RAX, (int32_t)(i * ty(v.base).size));
                emit_cast(v.base, w.base);
                emit_store(w.base, RBP, res + (int32_t)(i * ty(w.base).size));
            }
            a.lea(RAX, RBP, res, w.size);
            return true;
        }
        const bool shuffle = h == bh("__builtin_shuffle"), fixed = h == bh("__builtin_shufflevector");
        if (shuffle || fixed) {
            const uint32_t vt = gen_arg_as(UINT32_MAX, depth);
            const TypeRec v = ty(vt);
            out = {vt, false, 0, 0};
            if (v.kind != TY_VECTOR) { set_err(ERR_VECTOR); return true; }
            const uint32_t n = v.array_len, esz = ty(v.base).size, it = int_of_size(esz, true);
            const int32_t both = alloc_stack(v.size * 2u, v.align); // the two vectors next to each other
            emit_store(vt, RBP, both);
            uint32_t second = gen_arg_as(UINT32_MAX, depth);
            const bool two = fixed || cur.kind() != TK_RPAREN;
            if (ty(second).kind != TY_VECTOR || ty(second).size != v.size) { set_err(ERR_VECTOR); return true; }
            if (two) emit_store(second, RBP, both + (int32_t)v.size);
            if (fixed) {
                int64_t idx[64];
                uint32_t count = 0;
                while (cur.kind() != TK_RPAREN && cur.pos < cur.end && count < 64u) { idx[count++] = parse_const_expr(cur, *env, 0); if (!cur.match(TK_COMMA)) break; }
                close_args();
                out.type_id = tu_make_group(*env, TY_VECTOR, v.base, count);
                const int32_t res = alloc_stack(count * esz, 16);
                for (uint32_t i = 0; i < count; i++) {
                    if (idx[i] < 0) continue; // any value will do
                    if ((uint64_t)idx[i] >= 2u * n) { set_err(ERR_VECTOR); break; }
                    emit_load(it, RBP, both + (int32_t)((uint32_t)idx[i] * esz));
                    emit_store(it, RBP, res + (int32_t)(i * esz));
                }
                a.lea(RAX, RBP, res, count * esz);
                return true;
            }
            if (two) second = gen_arg_as(UINT32_MAX, depth);
            close_args();
            const TypeRec m = ty(second);
            if (m.kind != TY_VECTOR || m.array_len != n || !ty_is_int(ty(m.base))) { set_err(ERR_VECTOR); return true; }
            const int32_t mask = keep_value(TID_U64), res = alloc_stack(v.size, v.align);
            a.lea(R11, RBP, both, v.size * 2u);
            for (uint32_t i = 0; i < n; i++) {
                a.mov_rm64(RAX, RBP, mask);
                emit_load(m.base, RAX, (int32_t)(i * esz));
                a.and_ri64(RAX, (int32_t)(two ? 2u * n - 1u : n - 1u));
                a.imul_rri64(RAX, RAX, (int32_t)esz);
                a.add_rr64(RAX, R11);
                emit_load(it, RAX, 0);
                emit_store(it, RBP, res + (int32_t)(i * esz));
            }
            a.lea(RAX, RBP, res, v.size);
            return true;
        }
        return false;
    }
