#pragma once
#include "common.hpp"
#include "gpu_x86_enc.hpp"
#include "gpu_types.hpp"
#include "gpu_ir.hpp"
#include "host_elf_merge.hpp"
#include "host_x86_as.hpp"
#include <algorithm>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

// ============================================================
// Assembles the functions that contain inline asm, and the asm outside of functions.
//
// The GPU encodes everything else itself. For these it sends the function's IR, with the asm as text,
// because labels, sections and macros in it can reach across the whole file. Both go through one
// Assembler per file, and the object it gives is merged with the one from the GPU.
// ============================================================

namespace host_asm {

// ============================================================
// What the GPU hands over: functions that contain asm, as IR, and the text of the asm
// ============================================================
struct MiniFuncDesc {
    uint32_t sym_id;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t sec_off;          // 0 if standard .text
    uint32_t sec_len;          // 0 if standard .text
    uint32_t op_off;           // index into packed mini_ops
    uint32_t op_len;
    uint8_t  linkage;
    uint8_t  is_weak;
    uint8_t  used_callee_mask;
    uint8_t  pad;
    int32_t  callee_save_base;
};

struct MiniAliasDesc {
    uint32_t name_off;
    uint32_t name_len;
    uint32_t tgt_off;
    uint32_t tgt_len;
    uint8_t  linkage;
    uint8_t  is_weak;
    uint16_t pad;
};

struct MiniTuSlice {
    uint32_t tu_id;
    uint32_t compile_flags;
    uint32_t func_off, func_cnt;
    uint32_t alias_off, alias_cnt;
    uint32_t top_asm_off, top_asm_len;
};

struct MiniGasWavePack {
    std::vector<MiniTuSlice>   tus;
    std::vector<MiniFuncDesc>  funcs;
    std::vector<MiniAliasDesc> aliases;
    std::vector<IrOp>          ops;
    std::vector<char>          strs;
    std::vector<char>          asms;
};

// ============================================================
// Encodes IR ops, exactly like X64Asm in gpu_x86_enc.hpp
// ============================================================
struct HostX64Enc {
    x86as::Assembler& as;

    inline void emit8(uint8_t b) { as.byte(b); }
    inline void set_next_seg(uint8_t seg) {
        if (seg == 1) emit8(0x65);
        else if (seg == 2) emit8(0x64);
    }
    inline void emit16(uint16_t v) { emit8((uint8_t)(v & 0xFF)); emit8((uint8_t)(v >> 8)); }
    inline void emit32(uint32_t v) {
        emit8((uint8_t)(v & 0xFF)); emit8((uint8_t)((v >> 8) & 0xFF));
        emit8((uint8_t)((v >> 16) & 0xFF)); emit8((uint8_t)((v >> 24) & 0xFF));
    }
    inline void emit64(uint64_t v) { emit32((uint32_t)v); emit32((uint32_t)(v >> 32)); }
    // 4 bytes that become the address of a symbol
    inline void addr32(int sym, int64_t addend, bool pcrel, x86as::Mod mod = x86as::MOD_NONE, bool branch = false) {
        x86as::Fix f;
        f.size = 4;
        f.pcrel = pcrel;
        f.sign = true;
        f.val.sym = sym;
        f.val.c = addend;
        f.val.mod = mod;
        const uint32_t at = as.pos();
        emit32(0);
        as.add_fix(f, at, pcrel ? at + 4 : at, branch);
    }
    inline void rex(bool w, uint8_t r, uint8_t x, uint8_t b) {
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3);
        if (v != 0x40) emit8(v);
    }
    inline void rex_force(bool w, uint8_t r, uint8_t x, uint8_t b) {
        emit8(0x40 | (w ? 8 : 0) | ((r >> 3) << 2) | ((x >> 3) << 1) | (b >> 3));
    }
    inline void modrm(uint8_t mod, uint8_t reg, uint8_t rm) {
        emit8((uint8_t)((mod << 6) | ((reg & 7) << 3) | (rm & 7)));
    }
    inline void sib(uint8_t scale, uint8_t idx, uint8_t base) {
        emit8((uint8_t)((scale << 6) | ((idx & 7) << 3) | (base & 7)));
    }
    inline void emit_mem_disp(uint8_t reg_field, uint8_t base, int32_t disp) {
        uint8_t b3 = base & 7;
        if (disp == 0 && b3 != 5) {
            modrm(0, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
        } else if (disp >= -128 && disp <= 127) {
            modrm(1, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
            emit8((uint8_t)(int8_t)disp);
        } else {
            modrm(2, reg_field, base);
            if (b3 == 4) sib(0, 4, base);
            emit32((uint32_t)disp);
        }
    }

    inline void ud2() { emit8(0x0F); emit8(0x0B); }
    inline void ret() { emit8(0xC3); }
    inline void leave() { emit8(0xC9); }
    inline void push(uint8_t r) { if (r >= 8) emit8(0x41); emit8(0x50 + (r & 7)); }
    inline void pop(uint8_t r)  { if (r >= 8) emit8(0x41); emit8(0x58 + (r & 7)); }
    inline void mov_rr64(uint8_t d, uint8_t s) { rex(true, s, 0, d); emit8(0x89); modrm(3, s, d); }
    inline void mov_rr32(uint8_t d, uint8_t s) { rex(false, s, 0, d); emit8(0x89); modrm(3, s, d); }
    inline void mov_ri64(uint8_t d, uint64_t imm) {
        if (imm == 0) { rex(false, d, 0, d); emit8(0x31); modrm(3, d, d); }
        else if (imm <= 0x7FFFFFFFULL) { rex(false, 0, 0, d); emit8(0xB8 + (d & 7)); emit32((uint32_t)imm); }
        else if ((int64_t)imm >= -2147483648LL && (int64_t)imm <= 2147483647LL) {
            rex(true, 0, 0, d); emit8(0xC7); modrm(3, 0, d); emit32((uint32_t)(int32_t)imm);
        } else { rex(true, 0, 0, d); emit8(0xB8 + (d & 7)); emit64(imm); }
    }
    inline void mov_ri32(uint8_t d, uint32_t imm) {
        if (imm == 0) { rex(false, d, 0, d); emit8(0x31); modrm(3, d, d); }
        else { rex(false, 0, 0, d); emit8(0xB8 + (d & 7)); emit32(imm); }
    }
    inline void mov_rm64(uint8_t d, uint8_t b, int32_t disp)   { rex(true, d, 0, b); emit8(0x8B); emit_mem_disp(d, b, disp); }
    inline void mov_rm32(uint8_t d, uint8_t b, int32_t disp)   { rex(false, d, 0, b); emit8(0x8B); emit_mem_disp(d, b, disp); }
    inline void movsxd_rm(uint8_t d, uint8_t b, int32_t disp)  { rex(true, d, 0, b); emit8(0x63); emit_mem_disp(d, b, disp); }
    inline void movsx_rm8(uint8_t d, uint8_t b, int32_t disp)  { rex(true, d, 0, b); emit8(0x0F); emit8(0xBE); emit_mem_disp(d, b, disp); }
    inline void movzx_rm8(uint8_t d, uint8_t b, int32_t disp)  { rex(false, d, 0, b); emit8(0x0F); emit8(0xB6); emit_mem_disp(d, b, disp); }
    inline void movsx_rm16(uint8_t d, uint8_t b, int32_t disp) { rex(true, d, 0, b); emit8(0x0F); emit8(0xBF); emit_mem_disp(d, b, disp); }
    inline void movzx_rm16(uint8_t d, uint8_t b, int32_t disp) { rex(false, d, 0, b); emit8(0x0F); emit8(0xB7); emit_mem_disp(d, b, disp); }
    inline void mov_mr64(uint8_t b, int32_t disp, uint8_t s)   { rex(true, s, 0, b); emit8(0x89); emit_mem_disp(s, b, disp); }
    inline void mov_mr32(uint8_t b, int32_t disp, uint8_t s)   { rex(false, s, 0, b); emit8(0x89); emit_mem_disp(s, b, disp); }
    inline void mov_mr16(uint8_t b, int32_t disp, uint8_t s)   { emit8(0x66); rex(false, s, 0, b); emit8(0x89); emit_mem_disp(s, b, disp); }
    inline void mov_mr8(uint8_t b, int32_t disp, uint8_t s)    { if (s >= 4 || b >= 8) rex_force(false, s, 0, b); emit8(0x88); emit_mem_disp(s, b, disp); }
    inline void movsx_rr8(uint8_t d, uint8_t s)  { rex(true, d, 0, s); emit8(0x0F); emit8(0xBE); modrm(3, d, s); }
    inline void movzx_rr8(uint8_t d, uint8_t s)  { if (s >= 4 || d >= 8) rex_force(false, d, 0, s); emit8(0x0F); emit8(0xB6); modrm(3, d, s); }
    inline void movsx_rr16(uint8_t d, uint8_t s) { rex(true, d, 0, s); emit8(0x0F); emit8(0xBF); modrm(3, d, s); }
    inline void movzx_rr16(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xB7); modrm(3, d, s); }
    inline void movsxd_rr(uint8_t d, uint8_t s)  { rex(true, d, 0, s); emit8(0x63); modrm(3, d, s); }
    inline void lea(uint8_t d, uint8_t b, int32_t disp) { rex(true, d, 0, b); emit8(0x8D); emit_mem_disp(d, b, disp); }
    inline void lea_rip_reloc(uint8_t d, int32_t sym_idx, int64_t addend) {
        rex(true, d, 0, 0); emit8(0x8D); modrm(0, d, 5);
        addr32(sym_idx, addend, true);
    }
    inline void mov_rip_got(uint8_t d, int32_t sym_idx) {
        rex(true, d, 0, 0); emit8(0x8B); modrm(0, d, 5);
        addr32(sym_idx, 0, true, x86as::MOD_GOTPCREL_NORELAX);
    }
    // mov %fs:0, d; add sym@gottpoff(%rip), d
    inline void tls_addr(uint8_t d, int32_t sym_idx) {
        emit8(0x64); rex(true, d, 0, 0); emit8(0x8B); modrm(0, d, 4); emit8(0x25); emit32(0);
        rex(true, d, 0, 0); emit8(0x03); modrm(0, d, 5);
        addr32(sym_idx, 0, true, x86as::MOD_GOTTPOFF);
    }
    inline void mov_sym_32s(uint8_t d, int32_t sym_idx) {
        rex(true, 0, 0, d); emit8(0xC7); modrm(3, 0, d);
        addr32(sym_idx, 0, false);
    }
    inline void alu_rr64(uint8_t op, uint8_t d, uint8_t s) { rex(true, s, 0, d); emit8(op); modrm(3, s, d); }
    inline void alu_rr32(uint8_t op, uint8_t d, uint8_t s) { rex(false, s, 0, d); emit8(op); modrm(3, s, d); }
    inline void alu_ri64(uint8_t ext, uint8_t d, int32_t imm) {
        rex(true, 0, 0, d);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3, ext, d); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3, ext, d); emit32((uint32_t)imm); }
    }
    inline void alu_ri32(uint8_t ext, uint8_t d, int32_t imm) {
        rex(false, 0, 0, d);
        if (imm >= -128 && imm <= 127) { emit8(0x83); modrm(3, ext, d); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x81); modrm(3, ext, d); emit32((uint32_t)imm); }
    }
    inline void imul_rr64(uint8_t d, uint8_t s) { rex(true, d, 0, s); emit8(0x0F); emit8(0xAF); modrm(3, d, s); }
    inline void imul_rr32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xAF); modrm(3, d, s); }
    inline void imul_rri64(uint8_t d, uint8_t s, int32_t imm) {
        rex(true, d, 0, s);
        if (imm >= -128 && imm <= 127) { emit8(0x6B); modrm(3, d, s); emit8((uint8_t)(int8_t)imm); }
        else { emit8(0x69); modrm(3, d, s); emit32((uint32_t)imm); }
    }
    inline void cqo() { emit8(0x48); emit8(0x99); }
    inline void cdq() { emit8(0x99); }
    inline void u1_64(uint8_t ext, uint8_t r) { rex(true, 0, 0, r); emit8(0xF7); modrm(3, ext, r); }
    inline void u1_32(uint8_t ext, uint8_t r) { rex(false, 0, 0, r); emit8(0xF7); modrm(3, ext, r); }
    inline void shift_cl64(uint8_t ext, uint8_t d) { rex(true, 0, 0, d); emit8(0xD3); modrm(3, ext, d); }
    inline void shift_cl32(uint8_t ext, uint8_t d) { rex(false, 0, 0, d); emit8(0xD3); modrm(3, ext, d); }
    inline void shift_i64(uint8_t ext, uint8_t d, uint8_t imm) { rex(true, 0, 0, d); emit8(0xC1); modrm(3, ext, d); emit8(imm); }
    inline void setcc(uint8_t cc, uint8_t d) {
        if (d >= 4) rex_force(false, 0, 0, d);
        emit8(0x0F); emit8(0x90 + cc); modrm(3, 0, d);
        movzx_rr8(d, d);
    }
    inline void jmp_rel32(int label) { emit8(0xE9); addr32(label, 0, true); }
    inline void jcc_rel32(uint8_t cc, int label) { emit8(0x0F); emit8(0x80 + cc); addr32(label, 0, true); }
    inline void call_sym(int32_t sym_idx) {
        emit8(0xE8);
        addr32(sym_idx, 0, true, x86as::MOD_NONE, true);
    }
    inline void call_r64(uint8_t r) { rex(false, 0, 0, r); emit8(0xFF); modrm(3, 2, r); }
    inline void rep_movsb() { emit8(0xF3); emit8(0xA4); }
    inline void rep_stosb() { emit8(0xF3); emit8(0xAA); }
    inline void bswap32(uint8_t r) { rex(false, 0, 0, r); emit8(0x0F); emit8(0xC8 + (r & 7)); }
    inline void bswap64(uint8_t r) { rex(true,  0, 0, r); emit8(0x0F); emit8(0xC8 + (r & 7)); }
    inline void bsr32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xBD); modrm(3, d, s); }
    inline void bsr64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); emit8(0x0F); emit8(0xBD); modrm(3, d, s); }
    inline void bsf32(uint8_t d, uint8_t s) { rex(false, d, 0, s); emit8(0x0F); emit8(0xBC); modrm(3, d, s); }
    inline void bsf64(uint8_t d, uint8_t s) { rex(true,  d, 0, s); emit8(0x0F); emit8(0xBC); modrm(3, d, s); }
    inline void popcnt32(uint8_t d, uint8_t s) { emit8(0xF3); rex(false, d, 0, s); emit8(0x0F); emit8(0xB8); modrm(3, d, s); }
    inline void popcnt64(uint8_t d, uint8_t s) { emit8(0xF3); rex(true,  d, 0, s); emit8(0x0F); emit8(0xB8); modrm(3, d, s); }
    inline void sse_rr(uint8_t pfx, uint8_t op, uint8_t d, uint8_t s) {
        if (pfx) emit8(pfx);
        rex(false, d, 0, s); emit8(0x0F); emit8(op); modrm(3, d, s);
    }
    inline void sse_xm(uint8_t pfx, uint8_t d, uint8_t b, int32_t disp) {
        emit8(pfx); rex(false, d, 0, b); emit8(0x0F); emit8(0x10); emit_mem_disp(d, b, disp);
    }
    inline void sse_mx(uint8_t pfx, uint8_t b, int32_t disp, uint8_t s) {
        emit8(pfx); rex(false, s, 0, b); emit8(0x0F); emit8(0x11); emit_mem_disp(s, b, disp);
    }
    inline void movq_xr(uint8_t xd, uint8_t rs) { emit8(0x66); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x6E); modrm(3, xd, rs); }
    inline void movq_rx(uint8_t rd, uint8_t xs) { emit8(0x66); rex(true, xs, 0, rd); emit8(0x0F); emit8(0x7E); modrm(3, xs, rd); }
    inline void movd_xr(uint8_t xd, uint8_t rs) { emit8(0x66); rex(false, xd, 0, rs); emit8(0x0F); emit8(0x6E); modrm(3, xd, rs); }
    inline void movd_rx(uint8_t rd, uint8_t xs) { emit8(0x66); rex(false, xs, 0, rd); emit8(0x0F); emit8(0x7E); modrm(3, xs, rd); }
    inline void cvtsi2sd64(uint8_t xd, uint8_t rs) { emit8(0xF2); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x2A); modrm(3, xd, rs); }
    inline void cvtsi2ss64(uint8_t xd, uint8_t rs) { emit8(0xF3); rex(true, xd, 0, rs); emit8(0x0F); emit8(0x2A); modrm(3, xd, rs); }
    inline void cvttsd2si64(uint8_t rd, uint8_t xs) { emit8(0xF2); rex(true, rd, 0, xs); emit8(0x0F); emit8(0x2C); modrm(3, rd, xs); }
    inline void cvttss2si64(uint8_t rd, uint8_t xs) { emit8(0xF3); rex(true, rd, 0, xs); emit8(0x0F); emit8(0x2C); modrm(3, rd, xs); }
};

// Assembles one file's functions and top-level asm into `obj`. On failure returns false with the reason in `error`.
static inline bool assemble_tu(const MiniGasWavePack& pack, const MiniTuSlice& sl, std::vector<uint8_t>& obj, host_elf::AsmSymbols& syms, std::string& error)
{
    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    using namespace x86as;
    const std::string_view strs(pack.strs.data(), pack.strs.size()), asms(pack.asms.data(), pack.asms.size());
    auto slice = [](std::string_view s, uint64_t off, uint64_t len) { return off + len <= s.size() ? s.substr(off, len) : std::string_view(); };
    auto sv_from_packed = [&](uint64_t packed) { return slice(strs, packed & 0xFFFFFFFFULL, packed >> 32); };

    Assembler as;
    as.part_of_file = true;
    auto fail = [&](const std::string& m) { error = m; return false; };
    auto text = [&](std::string_view s, const std::string& where) {
        as.where = where;
        if (!as.source(s)) return fail(as.error);
        return true;
    };
    if (sl.top_asm_len > 0 && !text(slice(asms, sl.top_asm_off, sl.top_asm_len), "asm outside of functions")) return false;

    std::vector<int> labels;
    for (uint32_t fi = 0; fi < sl.func_cnt; fi++) {
        const MiniFuncDesc& fd = pack.funcs[sl.func_off + fi];
        const std::string fnm(slice(strs, fd.name_off, fd.name_len));
        as.set_section(fd.sec_len > 0 ? slice(strs, fd.sec_off, fd.sec_len) : std::string_view(".text"), SHF_A | SHF_X, SHT_PROGBITS);
        const int home = as.current_section();
        as.align(16);
        const int fsym = as.symbol(fnm);
        if (!as.define_here(fsym)) return fail(as.error);
        as.set_type(fsym, STT_FUNC);
        if (fd.linkage == LINK_GLOBAL) as.set_global(fsym, fd.is_weak);

        HostX64Enc enc{as};
        const IrOp* ops = pack.ops.data() + fd.op_off;
        const uint32_t n = fd.op_len;
        labels.assign(n + 1, -1); // of the ops that are jumped to; the last one is the end
        for (uint32_t i = 0; i < n; i++) if (ops[i].op == IR_JMP || ops[i].op == IR_JCC) { int& l = labels[std::min((uint32_t)ops[i].imm, n)]; if (l < 0) l = as.new_label(); }

        for (uint32_t i = 0; i < n; i++) {
            if (labels[i] >= 0) as.place(labels[i]);
            const IrOp& o = ops[i];
            int32_t d32 = (int32_t)(int64_t)o.imm;
            switch (o.op) {
                case IR_NOP: case IR_ASM_BARRIER: case IR_ASM_SYM: case IR_ASM_EDGE: case IR_NORETURN: case IR_FRESH: break;
                case IR_CLABEL: {
                    std::string lbl;
                    lbl.reserve(40);
                    lbl.append(".Lclbl_", 7);
                    lbl += std::to_string(fd.sym_id);
                    if (const uint32_t c = ir_copy(o)) { lbl.push_back('c'); lbl += std::to_string(c); }
                    if (o.aux > 0) { lbl.append("_i", 2); lbl += std::to_string(o.aux); }
                    lbl.push_back('_');
                    std::string_view cname = sv_from_packed(o.imm);
                    lbl.append(cname.data(), cname.size());
                    as.place(as.symbol(lbl));
                    break;
                }
                case IR_RAW_BYTES:
                case IR_CODE_BYTES:
                    for (uint8_t k = 0; k < o.r1; k++) enc.emit8((uint8_t)(o.imm >> (k * 8)));
                    break;
                case IR_UD2: enc.ud2(); break;
                case IR_RET: enc.ret(); break;
                case IR_LEAVE:
                    if (fd.used_callee_mask) {
                        int slot = 0;
                        for (int r = 0; r < 5; r++) {
                            if (fd.used_callee_mask & (1u << r)) {
                                enc.mov_rm64(CALLEE_REGS[r], RBP, fd.callee_save_base - slot * 8);
                                slot++;
                            }
                        }
                    }
                    enc.leave();
                    break;
                case IR_PROLOGUE_SUB_RSP:
                    if (o.imm != 0) {
                        enc.rex(true, 0, 0, RSP); enc.emit8(0x81); enc.modrm(3, 5, RSP); enc.emit32((uint32_t)o.imm);
                    }
                    if (fd.used_callee_mask) {
                        int slot = 0;
                        for (int r = 0; r < 5; r++) {
                            if (fd.used_callee_mask & (1u << r)) {
                                enc.mov_mr64(RBP, fd.callee_save_base - slot * 8, CALLEE_REGS[r]);
                                slot++;
                            }
                        }
                    }
                    break;
                case IR_PUSH: enc.push(o.r1); break;
                case IR_POP:  enc.pop(o.r1); break;
                case IR_MOV_RR64: enc.mov_rr64(o.r1, o.r2); break;
                case IR_MOV_RR32: enc.mov_rr32(o.r1, o.r2); break;
                case IR_MOV_RI64: enc.mov_ri64(o.r1, o.imm); break;
                case IR_MOV_RI32: enc.mov_ri32(o.r1, (uint32_t)o.imm); break;
                case IR_MOV_RM64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_rm64(o.r1, o.r2, d32); break; }
                case IR_MOV_RM32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_rm32(o.r1, o.r2, d32); break; }
                case IR_MOVSXD_RM:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsxd_rm(o.r1, o.r2, d32); break; }
                case IR_MOVSX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsx_rm8(o.r1, o.r2, d32); break; }
                case IR_MOVZX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movzx_rm8(o.r1, o.r2, d32); break; }
                case IR_MOVSX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movsx_rm16(o.r1, o.r2, d32); break; }
                case IR_MOVZX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.movzx_rm16(o.r1, o.r2, d32); break; }
                case IR_MOV_MR64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr64(o.r1, d32, o.r2); break; }
                case IR_MOV_MR32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr32(o.r1, d32, o.r2); break; }
                case IR_MOV_MR16:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr16(o.r1, d32, o.r2); break; }
                case IR_MOV_MR8:    { uint8_t sg = (o.flags >> 4) & 3u; if (sg) enc.set_next_seg(sg); enc.mov_mr8(o.r1, d32, o.r2); break; }
                case IR_MOVSX_RR8:  enc.movsx_rr8(o.r1, o.r2); break;
                case IR_MOVZX_RR8:  enc.movzx_rr8(o.r1, o.r2); break;
                case IR_MOVSX_RR16: enc.movsx_rr16(o.r1, o.r2); break;
                case IR_MOVZX_RR16: enc.movzx_rr16(o.r1, o.r2); break;
                case IR_MOVSXD_RR:  enc.movsxd_rr(o.r1, o.r2); break;
                case IR_LEA:        enc.lea(o.r1, o.r2, d32); break;
                case IR_LEA_RIP_RELOC: {
                    int64_t add = (int32_t)o.aux;
                    int sid = -1;
                    if (o.r2 == REL_SYM) {
                        sid = as.symbol(sv_from_packed(o.imm));
                    } else if (o.r2 == REL_RODATA) {
                        sid = as.symbol("__hip_cc_rodata"); add += (int64_t)(uint32_t)o.imm;
                    } else if (o.r2 == REL_DATA) {
                        sid = as.symbol("__hip_cc_data"); add += (int64_t)(uint32_t)o.imm;
                    } else if (o.r2 == REL_BSS) {
                        sid = as.symbol("__hip_cc_bss"); add += (int64_t)(uint32_t)o.imm;
                    }
                    if (sid >= 0) enc.lea_rip_reloc(o.r1, sid, add);
                    else { enc.rex(true, o.r1, 0, 0); enc.emit8(0x8D); enc.modrm(0, o.r1, 5); enc.emit32(0); }
                    break;
                }
                case IR_MOV_RIP_GOT: {
                    int sid = as.symbol(sv_from_packed(o.imm));
                    if (sl.compile_flags & CF_KERNEL_MODEL) enc.mov_sym_32s(o.r1, sid);
                    else enc.mov_rip_got(o.r1, sid);
                    break;
                }
                case IR_MOV_SYM_32S: {
                    int sid = as.symbol(sv_from_packed(o.imm));
                    enc.mov_sym_32s(o.r1, sid);
                    break;
                }
                case IR_TLS_ADDR: enc.tls_addr(o.r1, as.symbol(sv_from_packed(o.imm))); break;
                case IR_ADD_RR64:  enc.alu_rr64(0x01, o.r1, o.r2); break;
                case IR_SUB_RR64:  enc.alu_rr64(0x29, o.r1, o.r2); break;
                case IR_AND_RR64:  enc.alu_rr64(0x21, o.r1, o.r2); break;
                case IR_OR_RR64:   enc.alu_rr64(0x09, o.r1, o.r2); break;
                case IR_XOR_RR64:  enc.alu_rr64(0x31, o.r1, o.r2); break;
                case IR_CMP_RR64:  enc.alu_rr64(0x39, o.r1, o.r2); break;
                case IR_TEST_RR64: enc.alu_rr64(0x85, o.r1, o.r2); break;
                case IR_ADD_RR32:  enc.alu_rr32(0x01, o.r1, o.r2); break;
                case IR_SUB_RR32:  enc.alu_rr32(0x29, o.r1, o.r2); break;
                case IR_AND_RR32:  enc.alu_rr32(0x21, o.r1, o.r2); break;
                case IR_OR_RR32:   enc.alu_rr32(0x09, o.r1, o.r2); break;
                case IR_XOR_RR32:  enc.alu_rr32(0x31, o.r1, o.r2); break;
                case IR_CMP_RR32:  enc.alu_rr32(0x39, o.r1, o.r2); break;
                case IR_TEST_RR32: enc.alu_rr32(0x85, o.r1, o.r2); break;
                case IR_ADD_RI64:  enc.alu_ri64(0, o.r1, d32); break;
                case IR_OR_RI64:   enc.alu_ri64(1, o.r1, d32); break;
                case IR_AND_RI64:  enc.alu_ri64(4, o.r1, d32); break;
                case IR_SUB_RI64:  enc.alu_ri64(5, o.r1, d32); break;
                case IR_XOR_RI64:  enc.alu_ri64(6, o.r1, d32); break;
                case IR_CMP_RI64:  enc.alu_ri64(7, o.r1, d32); break;
                case IR_ADD_RI32:  enc.alu_ri32(0, o.r1, d32); break;
                case IR_OR_RI32:   enc.alu_ri32(1, o.r1, d32); break;
                case IR_AND_RI32:  enc.alu_ri32(4, o.r1, d32); break;
                case IR_SUB_RI32:  enc.alu_ri32(5, o.r1, d32); break;
                case IR_XOR_RI32:  enc.alu_ri32(6, o.r1, d32); break;
                case IR_CMP_RI32:  enc.alu_ri32(7, o.r1, d32); break;
                case IR_IMUL_RR64: enc.imul_rr64(o.r1, o.r2); break;
                case IR_IMUL_RR32: enc.imul_rr32(o.r1, o.r2); break;
                case IR_IMUL_RRI64:enc.imul_rri64(o.r1, o.r2, d32); break;
                case IR_CQO: enc.cqo(); break;
                case IR_CDQ: enc.cdq(); break;
                case IR_IDIV64: enc.u1_64(7, o.r1); break;
                case IR_DIV64:  enc.u1_64(6, o.r1); break;
                case IR_MUL64:  enc.u1_64(4, o.r1); break;
                case IR_IDIV32: enc.u1_32(7, o.r1); break;
                case IR_DIV32:  enc.u1_32(6, o.r1); break;
                case IR_NEG64:  enc.u1_64(3, o.r1); break;
                case IR_NOT64:  enc.u1_64(2, o.r1); break;
                case IR_NEG32:  enc.u1_32(3, o.r1); break;
                case IR_NOT32:  enc.u1_32(2, o.r1); break;
                case IR_SHL_CL64: enc.shift_cl64(4, o.r1); break;
                case IR_SHR_CL64: enc.shift_cl64(5, o.r1); break;
                case IR_SAR_CL64: enc.shift_cl64(7, o.r1); break;
                case IR_SHL_CL32: enc.shift_cl32(4, o.r1); break;
                case IR_SHR_CL32: enc.shift_cl32(5, o.r1); break;
                case IR_SAR_CL32: enc.shift_cl32(7, o.r1); break;
                case IR_SHL_I64:  enc.shift_i64(4, o.r1, o.r2); break;
                case IR_SHR_I64:  enc.shift_i64(5, o.r1, o.r2); break;
                case IR_SAR_I64:  enc.shift_i64(7, o.r1, o.r2); break;
                case IR_SETCC:    enc.setcc(o.r1, o.r2); break;
                case IR_JMP:      enc.jmp_rel32(labels[std::min((uint32_t)o.imm, n)]); break;
                case IR_JCC:      enc.jcc_rel32(o.r1, labels[std::min((uint32_t)o.imm, n)]); break;
                case IR_CALL_SYM: enc.call_sym(as.symbol(sv_from_packed(o.imm))); break;
                case IR_CALL_R64: enc.call_r64(o.r1); break;
                case IR_REP_MOVSB: enc.rep_movsb(); break;
                case IR_REP_STOSB: enc.rep_stosb(); break;
                case IR_BSWAP32:  enc.bswap32(o.r1); break;
                case IR_BSWAP64:  enc.bswap64(o.r1); break;
                case IR_BSR32:    enc.bsr32(o.r1, o.r2); break;
                case IR_BSR64:    enc.bsr64(o.r1, o.r2); break;
                case IR_BSF32:    enc.bsf32(o.r1, o.r2); break;
                case IR_BSF64:    enc.bsf64(o.r1, o.r2); break;
                case IR_POPCNT32: enc.popcnt32(o.r1, o.r2); break;
                case IR_POPCNT64: enc.popcnt64(o.r1, o.r2); break;
                case IR_MOVSD_RR: enc.sse_rr(0xF2, 0x10, o.r1, o.r2); break;
                case IR_MOVSS_RR: enc.sse_rr(0xF3, 0x10, o.r1, o.r2); break;
                case IR_MOVSD_XM: enc.sse_xm(0xF2, o.r1, o.r2, d32); break;
                case IR_MOVSD_MX: enc.sse_mx(0xF2, o.r1, d32, o.r2); break;
                case IR_MOVSS_XM: enc.sse_xm(0xF3, o.r1, o.r2, d32); break;
                case IR_MOVSS_MX: enc.sse_mx(0xF3, o.r1, d32, o.r2); break;
                case IR_MOVQ_XR:  enc.movq_xr(o.r1, o.r2); break;
                case IR_MOVQ_RX:  enc.movq_rx(o.r1, o.r2); break;
                case IR_MOVD_XR:  enc.movd_xr(o.r1, o.r2); break;
                case IR_MOVD_RX:  enc.movd_rx(o.r1, o.r2); break;
                case IR_ADDSD:    enc.sse_rr(0xF2, 0x58, o.r1, o.r2); break;
                case IR_SUBSD:    enc.sse_rr(0xF2, 0x5C, o.r1, o.r2); break;
                case IR_MULSD:    enc.sse_rr(0xF2, 0x59, o.r1, o.r2); break;
                case IR_DIVSD:    enc.sse_rr(0xF2, 0x5E, o.r1, o.r2); break;
                case IR_ADDSS:    enc.sse_rr(0xF3, 0x58, o.r1, o.r2); break;
                case IR_SUBSS:    enc.sse_rr(0xF3, 0x5C, o.r1, o.r2); break;
                case IR_MULSS:    enc.sse_rr(0xF3, 0x59, o.r1, o.r2); break;
                case IR_DIVSS:    enc.sse_rr(0xF3, 0x5E, o.r1, o.r2); break;
                case IR_UCOMISD:  enc.sse_rr(0x66, 0x2E, o.r1, o.r2); break;
                case IR_UCOMISS:  enc.sse_rr(0x00, 0x2E, o.r1, o.r2); break;
                case IR_PXOR_XX:  enc.sse_rr(0x66, 0xEF, o.r1, o.r2); break;
                case IR_CVTSS2SD: enc.sse_rr(0xF3, 0x5A, o.r1, o.r2); break;
                case IR_CVTSD2SS: enc.sse_rr(0xF2, 0x5A, o.r1, o.r2); break;
                case IR_CVTSI2SD64:  enc.cvtsi2sd64(o.r1, o.r2); break;
                case IR_CVTSI2SS64:  enc.cvtsi2ss64(o.r1, o.r2); break;
                case IR_CVTTSD2SI64: enc.cvttsd2si64(o.r1, o.r2); break;
                case IR_CVTTSS2SI64: enc.cvttss2si64(o.r1, o.r2); break;
                case IR_INLINE_ASM: {
                    std::string_view code = slice(asms, o.imm & 0xFFFFFFFFULL, o.imm >> 32);
                    std::string renamed;
                    if (const uint32_t c = ir_copy(o)) { // the labels of this copy, named as in IR_CLABEL
                        static constexpr std::string_view L = ".Lclbl_";
                        for (size_t at; (at = code.find(L)) != std::string_view::npos;) {
                            renamed.append(code.substr(0, at + L.size()));
                            code.remove_prefix(at + L.size());
                            while (!code.empty() && code[0] >= '0' && code[0] <= '9') code.remove_prefix(1); // the function it was written in
                            renamed += std::to_string(fd.sym_id) + "c" + std::to_string(c);
                        }
                        renamed.append(code);
                        code = renamed;
                    }
                    if (!text(code, "asm in function `" + fnm + "'")) return false;
                    if (as.current_section() != home) return fail("asm in function `" + fnm + "': it doesn't return to the section it began in");
                    if (as.current_mode() != 64) return fail("asm in function `" + fnm + "': it doesn't return to `.code64'");
                    as.code_follows();
                    break;
                }
                default: return fail("function `" + fnm + "': IR op " + std::to_string(o.op) + " can't be encoded next to asm");
            }
        }
        if (labels[n] >= 0) as.place(labels[n]);
        as.set_size_here(fsym);
    }

    for (uint32_t ai = 0; ai < sl.alias_cnt; ai++) {
        const MiniAliasDesc& ad = pack.aliases[sl.alias_off + ai];
        const int a = as.symbol(slice(strs, ad.name_off, ad.name_len));
        if (!as.set_alias(a, as.symbol(slice(strs, ad.tgt_off, ad.tgt_len)))) return fail(as.error);
        if (ad.linkage == LINK_GLOBAL) as.set_global(a, ad.is_weak);
    }
    as.where.clear();
    if (!as.finish(obj)) return fail(as.error);
    if (as.uses_groups()) return fail("asm: section groups, `unique' and linked sections are not supported in a C file");
    as.outside_symbols([&](const std::string& name, bool global, bool weak, uint8_t vis) { syms.attributes.push_back({name, global, weak, vis}); },
                       [&](const std::string& name, const std::string& target, int64_t add, bool global, bool weak) { syms.aliases.push_back({name, target, add, global, weak}); },
                       [&](const std::string& name, const std::string& version) { syms.versions.push_back({name, version}); });
    for (const auto& w : as.warnings) syms.warnings.push_back(w);
    return true;
}

} // namespace host_asm
