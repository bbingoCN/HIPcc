#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// ============================================================
// Encodes one x86 instruction in AT&T syntax. Every operand is checked against the forms the
// instruction has, and whatever matches none of them is an error, never a guess. Where several
// encodings do the same, this picks the one GNU as picks, so that tests can compare bytes.
//
// General-purpose and x87 instructions are spelled out here; the rest is in host_x86_table.inc.
// ============================================================
namespace x86as {

enum RegClass : uint8_t { RC_NONE, RC_B, RC_BH /* %ah.. as 4..7 */, RC_W, RC_D, RC_Q, RC_SEG, RC_CR, RC_DR, RC_ST, RC_MMX, RC_X, RC_Y, RC_Z, RC_K, RC_TMM, RC_IP /* 4 %eip, 8 %rip */ };
struct Reg { RegClass cls = RC_NONE; uint8_t num = 0; };

// What follows the @ of a symbol, `foo@PLT`
enum Mod : uint8_t { MOD_NONE, MOD_PLT, MOD_GOT, MOD_GOTOFF, MOD_GOTPCREL, MOD_GOTPCREL_NORELAX, MOD_GOTPLT, MOD_PLTOFF, MOD_TPOFF, MOD_NTPOFF, MOD_DTPOFF, MOD_GOTTPOFF, MOD_TLSGD, MOD_TLSLD, MOD_TLSDESC, MOD_TLSCALL, MOD_SIZE };

// sym - sub + c. The symbols are indices of the assembler, -1 for none.
struct Val {
    int64_t c = 0;
    int32_t sym = -1, sub = -1;
    Mod     mod = MOD_NONE;
    bool    is_const() const { return sym < 0 && sub < 0; }
};

struct Operand {
    enum Kind : uint8_t { None, RegOp, Imm, Mem } kind = None;
    Reg     reg;                       // RegOp
    Val     val;                       // Imm: the value; Mem: the displacement
    bool    has_disp = false;
    Reg     base, index;               // Mem; base may be %rip
    uint8_t scale = 0;                 // log2
    uint8_t seg = 0;                   // segment register + 1, 0 for none
    bool    star = false;              // `*operand` of an indirect branch
    uint8_t mask = 0, bcast = 0;       // {%k1}, {1to8}
    bool    zero = false;              // {z}
};

enum Rounding : uint8_t { RND_NONE, RND_RN, RND_RD, RND_RU, RND_RZ, RND_SAE };

struct Insn {
    std::string_view mn;
    Operand  op[5];                    // in AT&T order, destination last
    int      n = 0;
    uint8_t  mode = 64;                // 64, 32 or 16 bits
    // Prefixes written in front of the instruction, 0 for none
    uint8_t  seg = 0, addr = 0, data = 0, rep = 0, lock = 0, rex = 0;
    bool     vex = false, vex3 = false, evex = false, disp8 = false, disp32 = false, load = false, store = false; // {vex} and so on
    Rounding rnd = RND_NONE;
};

struct Fix {                           // a field to fill in once the symbols are known
    uint8_t off = 0, size = 0;
    bool    pcrel = false;             // relative to the end of the instruction
    bool    sign = false;              // sign-extended to 64 bits
    uint8_t relax = 0;                 // the linker may rewrite the instruction: 1 GOTPCRELX, 2 REX_GOTPCRELX
    Val     val;
    uint8_t raw = 0;                   // the relocation type, if .reloc gives it
};

struct Code {
    uint8_t b[32];
    uint8_t n = 0;
    Fix     fix[2];
    uint8_t nfix = 0;
    std::string err, warn;
    void put(uint8_t v) { if (n < sizeof b) b[n++] = v; }
};

inline Reg parse_reg(std::string_view s) { // without the %
    static const std::unordered_map<std::string_view, Reg> regs = [] {
        std::unordered_map<std::string_view, Reg> m;
        static const char* const Q[] = {"rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi"};
        static const char* const D[] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"};
        static const char* const W[] = {"ax", "cx", "dx", "bx", "sp", "bp", "si", "di"};
        static const char* const B[] = {"al", "cl", "dl", "bl", "spl", "bpl", "sil", "dil"};
        static const char* const H[] = {"ah", "ch", "dh", "bh"};
        static const char* const S[] = {"es", "cs", "ss", "ds", "fs", "gs"};
        for (uint8_t i = 0; i < 8; i++) { m[Q[i]] = {RC_Q, i}; m[D[i]] = {RC_D, i}; m[W[i]] = {RC_W, i}; m[B[i]] = {RC_B, i}; }
        for (uint8_t i = 0; i < 4; i++) m[H[i]] = {RC_BH, (uint8_t)(i + 4)};
        for (uint8_t i = 0; i < 6; i++) m[S[i]] = {RC_SEG, i};
        static std::vector<std::string> names; // owns the generated names
        names.reserve(256);
        auto add = [&](std::string n, RegClass c, int i) { names.push_back(std::move(n)); m[names.back()] = {c, (uint8_t)i}; };
        for (int i = 8; i < 16; i++) { std::string r = "r" + std::to_string(i); add(r, RC_Q, i); add(r + "d", RC_D, i); add(r + "w", RC_W, i); add(r + "b", RC_B, i); }
        for (int i = 0; i < 32; i++) { std::string n = std::to_string(i); add("xmm" + n, RC_X, i); add("ymm" + n, RC_Y, i); add("zmm" + n, RC_Z, i); }
        for (int i = 0; i < 16; i++) { std::string n = std::to_string(i); add("cr" + n, RC_CR, i); if (i < 8) { add("dr" + n, RC_DR, i); add("db" + n, RC_DR, i); add("mm" + n, RC_MMX, i); add("k" + n, RC_K, i); add("tmm" + n, RC_TMM, i); add("st(" + n + ")", RC_ST, i); } }
        m["st"] = {RC_ST, 0}; m["rip"] = {RC_IP, 8}; m["eip"] = {RC_IP, 4};
        return m;
    }();
    auto it = regs.find(s);
    return it == regs.end() ? Reg{} : it->second;
}

inline int cond_code(std::string_view c) {
    static const char* const CC[] = {"o", "no", "b", "ae", "e", "ne", "be", "a", "s", "ns", "p", "np", "l", "ge", "le", "g"};
    static const struct { const char* n; int c; } ALIAS[] = {{"c", 2}, {"nae", 2}, {"nb", 3}, {"nc", 3}, {"z", 4}, {"nz", 5}, {"na", 6}, {"nbe", 7}, {"pe", 10}, {"po", 11}, {"nge", 12}, {"nl", 13}, {"ng", 14}, {"nle", 15}};
    for (int i = 0; i < 16; i++) if (c == CC[i]) return i;
    for (const auto& a : ALIAS) if (c == a.n) return a.c;
    return -1;
}

namespace insn_detail {

inline int reg_size(RegClass c) { return c == RC_B || c == RC_BH ? 1 : c == RC_W ? 2 : c == RC_D ? 4 : c == RC_Q ? 8 : 0; }

enum CoreKind : uint8_t {
    C_ALU, C_TEST, C_MOV, C_MOVABS, C_XCHG, C_XADD, C_LEA, C_INCDEC, C_UNARY, C_IMUL, C_SHIFT, C_SHXD, C_BT, C_BITSCAN, C_PUSH, C_POP, C_PUSHF, C_RET, C_IRET, C_SYSRET, C_ENTER, C_LEAVE,
    C_INT, C_IO, C_NOP, C_BSWAP, C_STRING, C_XLAT, C_MOVX, C_MOVXD, C_CMOV, C_SET, C_LSEG, C_SELREG, C_LARLSL, C_JMP, C_LJMP, C_ARPL, C_BOUND, C_PUSHA, C_OLD, C_WAIT, C_FIXED, C_XABORT, C_HRESET, C_UMONITOR, C_PREFIT, C_CONVERT, C_DT, C_CLR
};
struct Core { CoreKind kind; uint8_t arg; uint8_t size; }; // size: from the suffix, 0 without one

inline const std::unordered_map<std::string_view, Core>& core_table() {
    static const std::unordered_map<std::string_view, Core> t = [] {
        std::unordered_map<std::string_view, Core> m;
        static std::vector<std::string> names;
        names.reserve(1024);
        auto one = [&](std::string n, CoreKind k, int arg, int size) { names.push_back(std::move(n)); m.emplace(names.back(), Core{k, (uint8_t)arg, (uint8_t)size}); };
        auto add = [&](const char* n, CoreKind k, int arg, const char* suffixes) {
            one(n, k, arg, 0);
            for (const char* s = suffixes; *s; s++) one(std::string(n) + *s, k, arg, *s == 'b' ? 1 : *s == 'w' ? 2 : *s == 'l' ? 4 : 8);
        };
        static const char* const ALU[] = {"add", "or", "adc", "sbb", "and", "sub", "xor", "cmp"};
        static const char* const SH[] = {"rol", "ror", "rcl", "rcr", "shl", "shr", "sal", "sar"};
        static const char* const UN[] = {"", "", "not", "neg", "mul", "", "div", "idiv"};
        static const char* const BT[] = {"bt", "bts", "btr", "btc"};
        for (int i = 0; i < 8; i++) { add(ALU[i], C_ALU, i, "bwlq"); add(SH[i], C_SHIFT, i == 6 ? 4 : i, "bwlq"); if (*UN[i]) add(UN[i], C_UNARY, i, "bwlq"); }
        for (int i = 0; i < 4; i++) add(BT[i], C_BT, i, "wlq");
        add("test", C_TEST, 0, "bwlq"); add("mov", C_MOV, 0, "bwlq"); add("movabs", C_MOVABS, 0, "bwlq"); add("xchg", C_XCHG, 0, "bwlq");
        add("xadd", C_XADD, 0xC0, "bwlq"); add("cmpxchg", C_XADD, 0xB0, "bwlq"); add("lea", C_LEA, 0, "wlq"); add("inc", C_INCDEC, 0, "bwlq"); add("dec", C_INCDEC, 1, "bwlq");
        add("imul", C_IMUL, 0, "bwlq"); add("shld", C_SHXD, 0xA4, "wlq"); add("shrd", C_SHXD, 0xAC, "wlq"); add("bsf", C_BITSCAN, 0xBC, "wlq"); add("bsr", C_BITSCAN, 0xBD, "wlq");
        add("push", C_PUSH, 0, "wlq"); add("pop", C_POP, 0, "wlq"); add("pushf", C_PUSHF, 0x9C, "wlq"); add("popf", C_PUSHF, 0x9D, "wlq");
        add("ret", C_RET, 0xC2, "wlq"); add("lret", C_RET, 0xCA, "wlq"); add("iret", C_IRET, 0, "wlq"); add("sysret", C_SYSRET, 0x07, "lq"); add("sysexit", C_SYSRET, 0x35, "lq");
        add("enter", C_ENTER, 0, "q"); add("leave", C_LEAVE, 0, "wlq"); add("int", C_INT, 0, ""); add("in", C_IO, 0xE4, "bwl"); add("out", C_IO, 0xE6, "bwl"); add("nop", C_NOP, 0, "wlq"); add("bswap", C_BSWAP, 0, "lq");
        add("movs", C_STRING, 0xA4, "bwlq"); add("cmps", C_STRING, 0xA6, "bwlq"); add("stos", C_STRING, 0xAA, "bwlq"); add("lods", C_STRING, 0xAC, "bwlq"); add("scas", C_STRING, 0xAE, "bwlq"); add("ins", C_STRING, 0x6C, "bwl"); add("outs", C_STRING, 0x6E, "bwl");
        one("movsd", C_STRING, 0xA4, 4); one("cmpsd", C_STRING, 0xA6, 4); // only without operands; with them they are in the table
        add("xlat", C_XLAT, 0, "b");
        // arg: opcode, size: 16 * source + destination, 0 for "from the register"
        for (int s = 0; s < 2; s++) {
            const std::string x = s ? "movs" : "movz";
            const int op = s ? 0xBE : 0xB6;
            one(x + "x", C_MOVX, op, 0); one(x + "xb", C_MOVX, op, 0x10); one(x + "xw", C_MOVX, op, 0x20); one(x + "b", C_MOVX, op, 0x10); one(x + "w", C_MOVX, op, 0x20); // movsb and movsw are string instructions first
            one(x + "bw", C_MOVX, op, 0x12); one(x + "bl", C_MOVX, op, 0x14); one(x + "bq", C_MOVX, op, 0x18); one(x + "wl", C_MOVX, op, 0x24); one(x + "wq", C_MOVX, op, 0x28);
        }
        one("movsxd", C_MOVXD, 0, 0); one("movslq", C_MOVXD, 0, 8); one("movsxdl", C_MOVXD, 0, 4);
        static const char* const ALLCC[] = {"o", "no", "b", "c", "nae", "ae", "nb", "nc", "e", "z", "ne", "nz", "be", "na", "a", "nbe", "s", "ns", "p", "pe", "np", "po", "l", "nge", "ge", "nl", "le", "ng", "g", "nle"};
        for (const char* c : ALLCC) { one(std::string("cmov") + c, C_CMOV, cond_code(c), 0); one(std::string("set") + c, C_SET, cond_code(c), 0); }
        for (const char* c : ALLCC) { add(("cmov" + std::string(c)).c_str(), C_CMOV, cond_code(c), "wlq"); one(std::string("set") + c + "b", C_SET, cond_code(c), 1); }
        add("lss", C_LSEG, 0xB2, "wl"); add("lfs", C_LSEG, 0xB4, "wl"); add("lgs", C_LSEG, 0xB5, "wl"); add("les", C_LSEG, 0, "wl"); add("lds", C_LSEG, 1, "wl");
        add("sldt", C_SELREG, 0, "wlq"); add("str", C_SELREG, 1, "wlq"); add("smsw", C_SELREG, 4, "wlq"); add("lar", C_LARLSL, 2, "wlq"); add("lsl", C_LARLSL, 3, "wlq");
        add("jmp", C_JMP, 4, "w"); add("call", C_JMP, 2, "wq"); one("jmpl", C_JMP, 4, 4); one("jmpq", C_JMP, 4, 8); one("calll", C_JMP, 2, 4);
        add("ljmp", C_LJMP, 5, "wl"); add("lcall", C_LJMP, 3, "wl");
        add("arpl", C_ARPL, 0, "w"); add("bound", C_BOUND, 0, "wl"); add("pusha", C_PUSHA, 0x60, "wl"); add("popa", C_PUSHA, 0x61, "wl");
        one("into", C_OLD, 0xCE, 0); one("daa", C_OLD, 0x27, 0); one("das", C_OLD, 0x2F, 0); one("aaa", C_OLD, 0x37, 0); one("aas", C_OLD, 0x3F, 0); one("salc", C_OLD, 0xD6, 0); one("aam", C_OLD, 0xD4, 0); one("aad", C_OLD, 0xD5, 0);
        one("wait", C_WAIT, 0, 0); one("fwait", C_WAIT, 0, 0); one("xabort", C_XABORT, 0, 0); one("hreset", C_HRESET, 0, 0); one("umonitor", C_UMONITOR, 0, 0);
        one("prefetchit0", C_PREFIT, 7, 0); one("prefetchit1", C_PREFIT, 6, 0);
        // These may name the registers they always use: %rax, then %ecx, %edx or %ebx.
        static const struct { const char* n; uint8_t op; } FIXED[] = {{"monitor", 0xC8}, {"mwait", 0xC9}, {"monitorx", 0xFA}, {"mwaitx", 0xFB}, {"vmrun", 0xD8}, {"vmload", 0xDA}, {"vmsave", 0xDB}, {"skinit", 0xDE}, {"invlpga", 0xDF}, {"clzero", 0xFC}, {"invlpgb", 0xFE}};
        for (const auto& f : FIXED) one(f.n, C_FIXED, f.op, 0);
        one("ud2a", C_WAIT, 1, 0); add("clr", C_CLR, 0, "bwlq");
        static const struct { const char* n; uint8_t op, size; } CONV[] = {{"cbtw", 0x98, 2}, {"cbw", 0x98, 2}, {"cwtl", 0x98, 4}, {"cwde", 0x98, 4}, {"cltq", 0x98, 8}, {"cdqe", 0x98, 8}, {"cwtd", 0x99, 2}, {"cwd", 0x99, 2}, {"cltd", 0x99, 4}, {"cdq", 0x99, 4}, {"cqto", 0x99, 8}, {"cqo", 0x99, 8}};
        for (const auto& f : CONV) one(f.n, C_CONVERT, f.op, f.size);
        add("sgdt", C_DT, 0, "wlq"); add("sidt", C_DT, 1, "wlq"); add("lgdt", C_DT, 2, "wlq"); add("lidt", C_DT, 3, "wlq");
        return m;
    }();
    return t;
}

// The lines of host_x86_table.inc by mnemonic.
inline const std::unordered_map<std::string_view, std::string_view>& form_table() {
    static const char TEXT[] =
#include "host_x86_table.inc"
        ;
    static const std::unordered_map<std::string_view, std::string_view> t = [] {
        std::unordered_map<std::string_view, std::string_view> m;
        m.reserve(2048);
        std::string_view s(TEXT, sizeof TEXT - 1);
        while (!s.empty()) {
            const size_t nl = s.find('\n'), sp = s.find(' ');
            m.emplace(s.substr(0, sp), s.substr(sp + 1, nl - sp - 1));
            s.remove_prefix(nl + 1);
        }
        return m;
    }();
    return t;
}

// Operand kinds of the table, as bits: the register classes, then these.
enum : uint32_t { K_MEM = 1u << 20, K_IMM = 1u << 21, K_VX = 1u << 22, K_VY = 1u << 23, K_VZ = 1u << 24 };

struct Form {
    char     space = 0;                // L, V, v or E
    uint8_t  pfx = 0;                  // 66, F3 or F2
    bool     data16 = false;           // 66 as the operand size on top of that
    uint8_t  map = 0, op = 0;
    int      digit = -1;
    int      after[4], nafter = 0;
    bool     w = false;
    int      len = 0;                  // 0 to 2
    int      n = 0;
    char     role[5] = {};
    uint32_t kinds[5] = {};
    bool     mask = false, need_mask = false, zero = false, round = false, sae = false, commute = false, only64 = false;
    int      bcast = 0, bcast_size = 0, unit = 0, store_op = -1, store_pp = 0; // element size; bytes per unit of an 8-bit displacement
};

struct Encoder {
    const Insn& in;
    Code&       out;
    uint8_t     p_wait = 0, p_seg, p_addr, p_data, p_rep, p_lock;
    bool        no_rex = false, need_rex = false, x87_name = false;

    Encoder(const Insn& i, Code& o) : in(i), out(o), p_seg(i.seg), p_addr(i.addr), p_data(i.data), p_rep(i.rep), p_lock(i.lock) {}

    std::string quoted() const { return "`" + std::string(in.mn) + "'"; }
    bool fail(const std::string& m) { if (out.err.empty()) out.err = m; return false; }
    bool mismatch() { return fail("operand type mismatch for " + quoted()); }

    static bool gpr(const Operand& o) { return o.kind == Operand::RegOp && o.reg.cls >= RC_B && o.reg.cls <= RC_Q; }
    static bool cls(const Operand& o, RegClass c) { return o.kind == Operand::RegOp && o.reg.cls == c; }
    static bool mem(const Operand& o) { return o.kind == Operand::Mem; }
    static bool imm(const Operand& o) { return o.kind == Operand::Imm; }
    static bool rm(const Operand& o) { return gpr(o) || mem(o); }
    static bool is(const Operand& o, RegClass c, int n) { return cls(o, c) && o.reg.num == n; }

    void set_data(int size) { // the operand-size prefix, if this size isn't the default
        if ((size == 2 && in.mode != 16) || (size == 4 && in.mode == 16)) p_data = p_data ? 1 : 0x66; // 1: twice
    }

    // Size of the operation: the suffix, else the registers. Every register has to have it.
    int size_of(int suffix, std::initializer_list<const Operand*> ops, int dflt = 4) {
        int sz = suffix;
        for (const Operand* o : ops) {
            if (!gpr(*o)) continue;
            const int r = reg_size(o->reg.cls);
            if (!sz) sz = r;
            if (r != sz) { fail(suffix ? "incorrect register used with the suffix of " + quoted() : "operand type mismatch for " + quoted()); return 0; }
        }
        if (!sz) {
            sz = in.mode == 16 && dflt == 4 ? 2 : dflt;
            if (!sz) { fail("the operand size of " + quoted() + " is unknown"); return 0; }
            out.warn = "no instruction mnemonic suffix given and no register operands; using default for " + quoted();
        }
        if (sz == 8 && in.mode != 64) { fail(quoted() + " needs 64-bit mode for 8-byte operands"); return 0; }
        return sz;
    }

    // ---- memory operands ----
    int addr_size(const Operand& m) const { // 2, 4 or 8
        const RegClass c = m.base.cls ? m.base.cls : (m.index.cls >= RC_W && m.index.cls <= RC_Q) ? m.index.cls : RC_NONE;
        if (c == RC_IP) return m.base.num;
        if (c) return reg_size(c);
        return in.addr ? (in.mode == 32 ? 2 : 4) : in.mode == 64 ? 8 : in.mode == 32 ? 4 : 2;
    }
    bool prepare_mem(const Operand& m) { // the prefixes
        if (in.seg == 0 && m.seg) {
            const bool stack = m.base.cls && m.base.cls != RC_IP && (m.base.num == 4 || m.base.num == 5) && addr_size(m) != 2;
            const bool bp16 = addr_size(m) == 2 && m.base.cls && m.base.num == 5;
            static const uint8_t SEG[] = {0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65};
            if (m.seg - 1 != (stack || bp16 ? 2 : 3)) p_seg = SEG[m.seg - 1];
        } else if (m.seg) return fail("two segment prefixes on " + quoted());
        const int a = addr_size(m);
        if ((in.mode == 64 && a == 2) || (in.mode != 64 && a == 8)) return fail("a memory operand of " + quoted() + " can't be used in " + std::to_string(in.mode) + "-bit mode");
        if (a != (in.mode == 64 ? 8 : in.mode == 32 ? 4 : 2)) p_addr = 0x67;
        else if (in.addr) return fail("the address size prefix contradicts the operand of " + quoted());
        return true;
    }
    void field(const Val& v, int size, bool sign, bool pcrel = false, uint8_t relax = 0) {
        out.fix[out.nfix++] = Fix{out.n, (uint8_t)size, pcrel, sign, relax, v};
        for (int i = 0; i < size; i++) out.put(0);
    }
    void raw(uint64_t v, int size) { for (int i = 0; i < size; i++) out.put((uint8_t)(v >> (8 * i))); }

    // ModRM, SIB and displacement. `unit` scales 8-bit displacements (EVEX).
    bool put_mem(int reg, const Operand& m, int unit, uint8_t relax) {
        reg = (reg & 7) << 3;
        const int a = addr_size(m);
        if (m.val.mod == MOD_TLSCALL) { // only marks the instruction for the linker
            Fix& f = out.fix[out.nfix++];
            f.val = m.val;
            Operand bare = m;
            bare.val = Val{};
            return put_mem(reg >> 3, bare, 1, 0);
        }
        const bool sym = !m.val.is_const();
        int64_t d = m.val.c;
        if (m.base.cls == RC_IP) {
            out.put(reg | 5);
            if (sym) field(m.val, 4, true, true, relax);
            else if (d != (int32_t)d) return fail("displacement out of range in " + quoted());
            else raw(d, 4);
            return true;
        }
        if (!sym) {
            if (a == 8 ? d != (int32_t)d : a == 4 ? d != (int32_t)d && d != (uint32_t)d : d != (int16_t)d && d != (uint16_t)d) return fail("displacement out of range in " + quoted());
            d = a == 2 ? (int16_t)d : (int32_t)d;
        }
        const bool short_ok = !sym && !in.disp32 && d % unit == 0 && d / unit == (int8_t)(d / unit);
        if (a == 2) {
            if (!m.base.cls && !m.index.cls) { out.put(reg | 6); if (sym) field(m.val, 2, false); else raw(d, 2); return true; }
            const int b = m.base.cls ? m.base.num : m.index.num, x = m.base.cls && m.index.cls ? m.index.num : -1;
            int r = -1;
            if (x < 0) r = b == 6 ? 4 : b == 7 ? 5 : b == 5 ? 6 : b == 3 ? 7 : -1;
            else if ((b == 3 || b == 5) && (x == 6 || x == 7)) r = (b == 5) * 2 + (x == 7);
            if (r < 0 || m.scale) return fail("invalid 16-bit memory operand of " + quoted());
            if (!sym && d == 0 && r != 6 && !in.disp8 && !in.disp32) out.put(reg | r);
            else if (short_ok) { out.put(0x40 | reg | r); out.put((uint8_t)(d / unit)); }
            else { out.put(0x80 | reg | r); if (sym) field(m.val, 2, false); else raw(d, 2); }
            return true;
        }
        const bool sign = a == 8;
        if (!m.base.cls) { // always 4 bytes; without a SIB byte ModRM would mean %rip in 64-bit mode
            if (m.index.cls || in.mode == 64) { out.put(reg | 4); out.put(m.scale << 6 | (m.index.cls ? m.index.num & 7 : 4) << 3 | 5); }
            else out.put(reg | 5);
            if (sym) field(m.val, 4, sign); else raw(d, 4);
            return true;
        }
        const int b = m.base.num & 7;
        const bool sib = m.index.cls || b == 4;
        const int mod = !sym && d == 0 && b != 5 && !in.disp8 && !in.disp32 ? 0 : short_ok ? 1 : 2;
        out.put(mod << 6 | reg | (sib ? 4 : b));
        if (sib) out.put(m.scale << 6 | (m.index.cls ? m.index.num & 7 : 4) << 3 | b);
        if (mod == 1) out.put((uint8_t)(d / unit));
        if (mod == 2) { if (sym) field(m.val, 4, sign); else raw(d, 4); }
        return true;
    }

    void put_prefixes() {
        if (p_data == 1) fail("two operand size prefixes on " + quoted());
        for (uint8_t p : {p_wait, p_seg, p_addr, p_data, p_rep, p_lock}) if (p) out.put(p);
    }
    void byte_reg(const Operand& o) { if (cls(o, RC_BH)) no_rex = true; else if (cls(o, RC_B) && o.reg.num >= 4) need_rex = true; }
    static void put_escape(Code& out, int map, int op) {
        if (map) out.put(0x0F);
        if (map == 2) out.put(0x38);
        if (map == 3) out.put(0x3A);
        out.put((uint8_t)op);
    }
    bool put_rex(bool w, int r, int x, int b) {
        const uint8_t v = 0x40 | (w ? 8 : 0) | (r & 8) >> 1 | (x & 8) >> 2 | (b & 8) >> 3 | in.rex;
        if (v == 0x40 && !need_rex && !in.rex) return true;
        if (no_rex) return fail("%ah, %bh, %ch and %dh can't be used in this form of " + quoted());
        if (in.mode != 64) return fail(quoted() + " needs 64-bit mode for these operands");
        out.put(v);
        return true;
    }

    // [prefixes] [REX] opcode ModRM. `reg` is the register or digit of the middle field.
    bool modrm(int map, int op, int size, int reg, const Operand& r, uint8_t relax = 0) {
        if (mem(r) && r.index.cls >= RC_X) return fail(quoted() + " doesn't take a vector of addresses");
        if (mem(r) && !prepare_mem(r)) return false;
        const int x = mem(r) && r.index.cls ? r.index.num : 0, b = mem(r) ? (r.base.cls && r.base.cls != RC_IP ? r.base.num : 0) : r.reg.num;
        put_prefixes();
        if (!out.err.empty()) return false;
        if (!put_rex(size == 8, reg, x, b)) return false;
        const uint8_t rl = relax && r.val.mod == MOD_GOTPCREL ? (out.n && (out.b[out.n - 1] & 0xF0) == 0x40 ? 2 : 1) : 0;
        put_escape(out, map, op);
        if (mem(r)) return put_mem(reg, r, 1, rl);
        out.put(0xC0 | (reg & 7) << 3 | (r.reg.num & 7));
        return true;
    }
    // [prefixes] [REX] opcode, with a register in the low three bits of the opcode if `r` is given
    bool plain(int map, int op, int size = 0, const Operand* r = nullptr) {
        put_prefixes();
        if (!out.err.empty()) return false;
        if (!put_rex(size == 8, 0, 0, r ? r->reg.num : 0)) return false;
        put_escape(out, map, op + (r ? r->reg.num & 7 : 0));
        return true;
    }

    static int64_t narrow(int64_t v, int size) { return size == 1 ? (int8_t)v : size == 2 ? (int16_t)v : size == 4 ? (int32_t)v : v; }
    bool fits_imm8(const Operand& o, int size) const {
        const int64_t v = narrow(o.val.c == (uint32_t)o.val.c ? (int32_t)o.val.c : o.val.c, size), lim = size < 8 ? int64_t(1) << (8 * size) : INT64_MAX;
        return o.val.is_const() && v == (int8_t)v && (o.val.c < lim || o.val.c == 0xFFFFFFFF) && o.val.c >= -lim;
    }

    // An immediate of an operation on `size` bytes: 8-byte ones have 4 bytes, sign-extended.
    bool put_imm(const Operand& o, int size) {
        const int n = size == 8 ? 4 : size;
        if (!o.val.is_const()) { field(o.val, n, size == 8); return true; }
        const int64_t v = o.val.c;
        if (size == 8) { if (v != (int32_t)v) return mismatch(); }
        else if (v < -(int64_t(1) << (8 * n)) || v >= int64_t(1) << (8 * n)) out.warn = "immediate of " + quoted() + " shortened to " + std::to_string(8 * n) + " bits";
        raw(v, n);
        return true;
    }
    bool put_imm8(const Operand& o, bool any_sign = false) { // counts, ports, selectors of a function
        if (!o.val.is_const()) { field(o.val, 1, false); return true; }
        if (o.val.c > 255 || o.val.c < (any_sign ? -128 : 0)) return mismatch();
        out.put((uint8_t)o.val.c);
        return true;
    }

    // ---- general-purpose instructions ----
    bool core(const Core& c) {
        const Operand& a = in.op[0];
        const Operand& d = in.op[in.n ? in.n - 1 : 0]; // the destination
        const int n = in.n, arg = c.arg;
        int sz = c.size;
        for (int i = 0; i < n; i++) if (in.op[i].star != (c.kind == C_JMP || c.kind == C_LJMP) && !(c.kind == C_LJMP && imm(in.op[i]))) return fail(in.op[i].star ? "`*' is not allowed in " + quoted() : "an indirect " + quoted() + " needs `*'");
        for (int i = 0; i < n; i++) byte_reg(in.op[i]);
        const CoreKind k = c.kind;
        if (in.lock && !(n && (mem(d) || (k == C_XCHG && mem(a))) && ((k == C_ALU && arg != 7) || (k == C_BT && arg != 0) || k == C_XADD || k == C_INCDEC || (k == C_UNARY && arg < 4) || k == C_XCHG))) return fail(quoted() + " can't be locked");
        if (in.rep && !in.lock && k != C_STRING && k != C_RET && !(k == C_NOP && !n) && k != C_BITSCAN && !(k == C_MOV && mem(d) && in.rep == 0xF3)) return fail("`rep' can't be used with " + quoted());
        switch (c.kind) {
            case C_ALU:
                if (n != 2 || !rm(d) || !(rm(a) || imm(a)) || (mem(a) && mem(d))) return mismatch();
                if (!(sz = size_of(sz, {&a, &d}))) return false;
                set_data(sz);
                if (imm(a)) {
                    if (sz > 1 && fits_imm8(a, sz)) { if (!modrm(0, 0x83, sz, arg, d)) return false; out.put((uint8_t)a.val.c); return true; }
                    if (gpr(d) && d.reg.num == 0) return plain(0, arg << 3 | 4 | (sz > 1), sz) && put_imm(a, sz);
                    return modrm(0, sz > 1 ? 0x81 : 0x80, sz, arg, d) && put_imm(a, sz);
                }
                if (mem(a) || (in.load && gpr(a))) return modrm(0, arg << 3 | 2 | (sz > 1), sz, d.reg.num, a, sz > 2);
                return modrm(0, arg << 3 | (sz > 1), sz, a.reg.num, d);
            case C_TEST:
                if (n != 2 || !rm(d) || !(rm(a) || imm(a)) || (mem(a) && mem(d))) return mismatch();
                if (!(sz = size_of(sz, {&a, &d}))) return false;
                set_data(sz);
                if (imm(a)) {
                    if (gpr(d) && d.reg.num == 0) return plain(0, 0xA8 | (sz > 1), sz) && put_imm(a, sz);
                    return modrm(0, 0xF6 | (sz > 1), sz, 0, d) && put_imm(a, sz);
                }
                return mem(a) ? modrm(0, 0x84 | (sz > 1), sz, d.reg.num, a, sz > 2) : modrm(0, 0x84 | (sz > 1), sz, a.reg.num, d, sz > 2);
            case C_MOV: case C_MOVABS: return mov(c);
            case C_XCHG: {
                if (n != 2 || !rm(a) || !rm(d) || (mem(a) && mem(d))) return mismatch();
                if (!(sz = size_of(sz, {&a, &d}))) return false;
                set_data(sz);
                if (gpr(a) && gpr(d) && sz > 1 && (a.reg.num == 0 || d.reg.num == 0) && !(sz == 4 && a.reg.num == d.reg.num && in.mode == 64)) return plain(0, 0x90, a.reg.num == d.reg.num ? 0 : sz, a.reg.num ? &a : &d);
                return mem(a) ? modrm(0, 0x86 | (sz > 1), sz, d.reg.num, a) : modrm(0, 0x86 | (sz > 1), sz, a.reg.num, d);
            }
            case C_XADD:
                if (n != 2 || !gpr(a) || !rm(d) || !(sz = size_of(sz, {&a, &d}))) return mismatch();
                set_data(sz);
                return modrm(1, arg | (sz > 1), sz, a.reg.num, d);
            case C_LEA:
                if (n != 2 || !mem(a) || !gpr(d) || cls(d, RC_B) || cls(d, RC_BH) || !(sz = size_of(sz, {&d}))) return mismatch();
                set_data(sz);
                return modrm(0, 0x8D, sz, d.reg.num, a);
            case C_INCDEC: case C_UNARY:
                if (n == 2 && c.kind == C_UNARY && arg >= 6 && gpr(d) && d.reg.num == 0 && rm(a)) { if (!(sz = size_of(sz, {&a, &d}))) return false; }
                else if (n != 1 || !rm(a) || !(sz = size_of(sz, {&a}))) return mismatch();
                set_data(sz);
                if (c.kind == C_INCDEC) { if (in.mode != 64 && gpr(a) && sz > 1) return plain(0, 0x40 | arg << 3, sz, &a); return modrm(0, 0xFE | (sz > 1), sz, arg, a); }
                return modrm(0, 0xF6 | (sz > 1), sz, arg, a);
            case C_IMUL:
                if (n == 1) { if (!rm(a) || !(sz = size_of(sz, {&a}))) return mismatch(); set_data(sz); return modrm(0, 0xF6 | (sz > 1), sz, 5, a); }
                if (n < 2 || n > 3 || !gpr(d) || (n == 2 && !rm(a) && !imm(a)) || (n == 3 && (!imm(a) || !rm(in.op[1]))) || !(n == 3 ? (sz = size_of(sz, {&in.op[1], &d})) : (sz = size_of(sz, {&a, &d}))) || sz == 1) return mismatch();
                set_data(sz);
                if (n == 2 && !imm(a)) return modrm(1, 0xAF, sz, d.reg.num, a);
                if (fits_imm8(a, sz)) { if (!modrm(0, 0x6B, sz, d.reg.num, in.op[1])) return false; out.put((uint8_t)a.val.c); return true; }
                return modrm(0, 0x69, sz, d.reg.num, in.op[1]) && put_imm(a, sz);
            case C_SHIFT: {
                if (n < 1 || n > 2 || !rm(d) || (n == 2 && !imm(a) && !is(a, RC_B, 1)) || !(sz = size_of(sz, {&d}))) return mismatch();
                set_data(sz);
                if (n == 1 || (imm(a) && a.val.is_const() && a.val.c == 1)) return modrm(0, 0xD0 | (sz > 1), sz, arg, d);
                if (!imm(a)) return modrm(0, 0xD2 | (sz > 1), sz, arg, d);
                return modrm(0, 0xC0 | (sz > 1), sz, arg, d) && put_imm8(a);
            }
            case C_SHXD: {
                const Operand& s = in.op[n == 3 ? 1 : 0];
                if (n < 2 || n > 3 || !gpr(s) || !rm(d) || (n == 3 && !imm(a) && !is(a, RC_B, 1)) || !(sz = size_of(sz, {&s, &d})) || sz == 1) return mismatch();
                set_data(sz);
                if (n == 3 && imm(a)) return modrm(1, arg, sz, s.reg.num, d) && put_imm8(a);
                return modrm(1, arg + 1, sz, s.reg.num, d);
            }
            case C_BT:
                if (n != 2 || !rm(d) || !(gpr(a) || imm(a)) || !(sz = size_of(sz, {&a, &d})) || sz == 1) return mismatch();
                set_data(sz);
                if (imm(a)) return modrm(1, 0xBA, sz, 4 + arg, d) && put_imm8(a);
                return modrm(1, 0xA3 + 8 * arg, sz, a.reg.num, d);
            case C_BITSCAN:
                if (n != 2 || !rm(a) || !gpr(d) || !(sz = size_of(sz, {&a, &d})) || sz == 1) return mismatch();
                set_data(sz);
                return modrm(1, arg, sz, d.reg.num, a);
            case C_PUSH: case C_POP: {
                if (n != 1) return mismatch();
                const int word = in.mode == 64 ? 8 : in.mode == 32 ? 4 : 2;
                if (gpr(a) && !sz) sz = reg_size(a.reg.cls);
                if (!sz) sz = word;
                if (sz == 1 || (in.mode == 64 && sz == 4) || (in.mode != 64 && sz == 8) || (gpr(a) && reg_size(a.reg.cls) != sz)) return mismatch();
                set_data(sz);
                if (cls(a, RC_SEG)) {
                    if (a.reg.num >= 4) return plain(1, 0xA0 + (a.reg.num - 4) * 8 + (c.kind == C_POP));
                    if (in.mode == 64 || (c.kind == C_POP && a.reg.num == 1)) return mismatch();
                    return plain(0, a.reg.num * 8 + 6 + (c.kind == C_POP));
                }
                if (gpr(a)) return plain(0, c.kind == C_PUSH ? 0x50 : 0x58, 4, &a);
                if (mem(a)) return c.kind == C_PUSH ? modrm(0, 0xFF, 4, 6, a, sz == word) : modrm(0, 0x8F, 4, 0, a);
                if (!imm(a) || c.kind == C_POP) return mismatch();
                if (fits_imm8(a, sz)) { if (!plain(0, 0x6A)) return false; out.put((uint8_t)a.val.c); return true; }
                return plain(0, 0x68) && put_imm(a, sz);
            }
            case C_PUSHF:
                if (n || (sz == 4 && in.mode == 64) || (sz == 8 && in.mode != 64)) return mismatch();
                set_data(sz);
                return plain(0, arg);
            case C_RET:
                if (n > 1 || (n && !imm(a)) || (sz == 8 && in.mode != 64) || (arg == 0xC2 && sz == 4 && in.mode == 64)) return mismatch();
                if (sz) set_data(sz);
                if (!plain(0, arg + (n == 0), arg == 0xCA ? sz : 0)) return false;
                if (!n) return true;
                if (a.val.is_const() && (a.val.c < 0 || a.val.c > 0xFFFF)) return mismatch();
                return put_imm(a, 2);
            case C_IRET:
                if (n || (sz == 8 && in.mode != 64)) return mismatch();
                if (sz) set_data(sz);
                return plain(0, 0xCF, sz);
            case C_SYSRET:
                if (n || (sz == 8 && in.mode != 64)) return mismatch();
                if (sz) set_data(sz);
                return plain(1, arg, sz);
            case C_ENTER:
                if (n != 2 || !imm(a) || !imm(d) || !a.val.is_const() || !d.val.is_const() || a.val.c < 0 || a.val.c > 0xFFFF) return mismatch();
                return plain(0, 0xC8) && put_imm(a, 2) && put_imm8(d);
            case C_LEAVE:
                if (n || (sz == 4 && in.mode == 64) || (sz == 8 && in.mode != 64)) return mismatch();
                if (sz) set_data(sz);
                return plain(0, 0xC9);
            case C_INT:
                if (n != 1 || !imm(a) || !a.val.is_const()) return mismatch();
                if (a.val.c == 3) return plain(0, 0xCC);
                return plain(0, 0xCD) && put_imm8(a);
            case C_IO: { // in port, %al; out %al, port. The accumulator may be left out, and the port may be written (%dx).
                const Operand *port, *acc = nullptr;
                const bool is_out = arg == 0xE6;
                if (n == 1) port = &a;
                else if (n == 2) { port = is_out ? &d : &a; acc = is_out ? &a : &d; }
                else return mismatch();
                if (acc) { if (!gpr(*acc) || acc->reg.num != 0 || cls(*acc, RC_BH) || cls(*acc, RC_Q) || !(sz = size_of(sz, {acc}))) return mismatch(); }
                else if (!sz) return mismatch();
                set_data(sz);
                if (is(*port, RC_W, 2) || (mem(*port) && port->base.cls == RC_W && port->base.num == 2 && !port->index.cls && !port->has_disp)) return plain(0, arg + 8 + (sz > 1));
                return imm(*port) && plain(0, arg + (sz > 1)) && put_imm8(*port) ? true : mismatch();
            }
            case C_NOP:
                if (n == 0) return sz ? mismatch() : plain(0, 0x90);
                if (n != 1 || !rm(a) || !(sz = size_of(sz, {&a})) || sz == 1) return mismatch();
                set_data(sz);
                return modrm(1, 0x1F, sz, 0, a);
            case C_BSWAP:
                if (n != 1 || !gpr(a) || !(sz = size_of(sz, {&a})) || sz < 4) return mismatch();
                set_data(sz);
                return plain(1, 0xC8, sz, &a);
            case C_STRING: return string_op(arg, sz);
            case C_XLAT:
                if (n > 1 || (n && !(mem(a) && a.base.cls >= RC_W && a.base.cls <= RC_Q && a.base.num == 3 && !a.index.cls && !a.has_disp))) return mismatch();
                if (n && !prepare_mem(a)) return false;
                return plain(0, 0xD7);
            case C_MOVX: { // size: 16 * source + destination
                int from = sz >> 4, to = sz & 15;
                if (n != 2 || !rm(a) || !gpr(d)) return mismatch();
                if (!to) to = reg_size(d.reg.cls);
                if (!from) { from = gpr(a) ? reg_size(a.reg.cls) : 1; if (mem(a)) out.warn = "no instruction mnemonic suffix given and no register operands; using default for " + quoted(); }
                if (reg_size(d.reg.cls) != to || (gpr(a) && reg_size(a.reg.cls) != from) || from > 2 || to <= from) return mismatch();
                set_data(to);
                return modrm(1, arg | (from == 2), to, d.reg.num, a);
            }
            case C_MOVXD:
                if (n != 2 || !rm(a) || !gpr(d) || (gpr(a) && !cls(a, RC_D)) || in.mode != 64) return mismatch();
                if (!sz) sz = reg_size(d.reg.cls);
                if (reg_size(d.reg.cls) != sz || sz < 2) return mismatch();
                set_data(sz);
                return modrm(0, 0x63, sz, d.reg.num, a);
            case C_CMOV:
                if (n != 2 || !rm(a) || !gpr(d) || !(sz = size_of(sz, {&a, &d})) || sz == 1) return mismatch();
                set_data(sz);
                return modrm(1, 0x40 | arg, sz, d.reg.num, a);
            case C_SET:
                if (n != 1 || !rm(a) || (gpr(a) && reg_size(a.reg.cls) != 1)) return mismatch();
                return modrm(1, 0x90 | arg, 0, 0, a);
            case C_LSEG:
                if (n != 2 || !mem(a) || !gpr(d) || !(sz = size_of(sz, {&d})) || sz == 1 || sz == 8) return mismatch();
                if (arg < 2 && in.mode == 64) return fail(quoted() + " is not supported in 64-bit mode");
                set_data(sz);
                return arg < 2 ? modrm(0, 0xC4 + arg, 0, d.reg.num, a) : modrm(1, arg, 0, d.reg.num, a);
            case C_SELREG: // memory operands are always 2 bytes
                if (n != 1 || !rm(a) || (gpr(a) && !(sz = size_of(sz, {&a}))) || sz == 1 || (mem(a) && sz > 2)) return mismatch();
                if (gpr(a)) set_data(sz);
                return modrm(1, arg == 4 ? 1 : 0, arg == 4 && gpr(a) ? sz : 0, arg, a);
            case C_LARLSL:
                if (n != 2 || !rm(a) || !gpr(d) || cls(d, RC_B) || cls(d, RC_BH) || (gpr(a) && reg_size(a.reg.cls) == 1)) return mismatch();
                if ((sz && sz != reg_size(d.reg.cls)) || (gpr(a) && !cls(a, RC_W) && a.reg.cls != d.reg.cls)) return mismatch();
                set_data(reg_size(d.reg.cls));
                return modrm(1, arg, 0, d.reg.num, a);
            case C_JMP: { // the direct ones are the assembler's, which picks their length
                if (n != 1 || !rm(a)) return mismatch();
                const int word = in.mode == 64 ? 8 : in.mode == 32 ? 4 : 2;
                if (gpr(a)) { if (sz && sz != reg_size(a.reg.cls)) return mismatch(); sz = reg_size(a.reg.cls); }
                if (!sz) sz = word;
                if (sz == 1 || (sz != word && sz != 2 && !(in.mode == 16 && sz == 4))) return mismatch();
                set_data(sz);
                return modrm(0, 0xFF, 0, arg, a, sz == word);
            }
            case C_LJMP:
                if (n == 2 && imm(a) && imm(d) && in.mode != 64) {
                    if (!sz) sz = in.mode == 16 ? 2 : 4;
                    set_data(sz);
                    return plain(0, arg == 5 ? 0xEA : 0x9A) && put_imm(d, sz) && put_imm(a, 2);
                }
                if (n != 1 || !mem(a)) return mismatch();
                if (sz) set_data(sz);
                return modrm(0, 0xFF, 0, arg, a);
            case C_ARPL:
                if (n != 2 || !cls(a, RC_W) || !(cls(d, RC_W) || mem(d))) return mismatch();
                if (in.mode == 64) return fail("`arpl' is not supported in 64-bit mode");
                return modrm(0, 0x63, 0, a.reg.num, d);
            case C_BOUND:
                if (n != 2 || !gpr(a) || !mem(d) || !(sz = size_of(sz, {&a})) || sz == 1) return mismatch();
                if (in.mode == 64) return fail("`bound' is not supported in 64-bit mode");
                set_data(sz);
                return modrm(0, 0x62, 0, a.reg.num, d);
            case C_PUSHA: case C_OLD:
                if (in.mode == 64) return fail(quoted() + " is not supported in 64-bit mode");
                if (n && !(n == 1 && (arg == 0xD4 || arg == 0xD5) && imm(a))) return mismatch();
                if (sz) set_data(sz);
                if (!plain(0, arg)) return false;
                if (arg == 0xD4 || arg == 0xD5) { if (n) return put_imm8(a); out.put(10); }
                return true;
            case C_WAIT:
                if (n) return mismatch();
                return arg ? plain(1, 0x0B) : plain(0, 0x9B);
            case C_XABORT:
                if (n != 1 || !imm(a) || !plain(0, 0xC6)) return mismatch();
                out.put(0xF8);
                return put_imm8(a);
            case C_HRESET:
                if (n > 2 || n < 1 || !imm(a) || n == 2) return mismatch();
                p_rep = 0xF3;
                if (!plain(3, 0xF0)) return false;
                out.put(0xC0);
                return put_imm8(a);
            case C_UMONITOR: {
                if (n != 1 || !gpr(a) || reg_size(a.reg.cls) < 2) return mismatch();
                const int s = reg_size(a.reg.cls);
                if ((in.mode == 64 && s == 2) || (in.mode != 64 && s == 8)) return mismatch();
                if (s != in.mode / 8) p_addr = 0x67;
                p_rep = 0xF3;
                return modrm(1, 0xAE, 0, 6, a);
            }
            case C_CLR:
                if (n != 1 || !gpr(a) || !(sz = size_of(sz, {&a}))) return mismatch();
                set_data(sz);
                return modrm(0, 0x30 | (sz > 1), sz, a.reg.num, a);
            case C_CONVERT:
                if (n || (sz == 8 && in.mode != 64)) return mismatch();
                set_data(sz);
                return plain(0, arg, sz);
            case C_DT: // the suffix only says how much of the address counts, which is always 8 bytes in 64-bit mode
                if (n != 1 || !mem(a) || (sz && (in.mode == 64) != (sz == 8))) return mismatch();
                if (sz) set_data(sz);
                return modrm(1, 0x01, 0, arg, a);
            case C_PREFIT:
                if (n != 1 || !mem(a) || a.base.cls != RC_IP) return mismatch();
                return modrm(1, 0x18, 0, arg, a);
            case C_FIXED: {
                // %rax may be %eax to use a 32-bit address; the others are counted as 32 bits even if written as 64.
                const bool addr_first = arg != 0xC9 && arg != 0xFB && arg != 0xDE;
                static const uint8_t ORDER[] = {0, 1, 2};
                for (int i = 0; i < n; i++) {
                    const int want = arg == 0xFB && i == 2 ? 3 : i < 3 ? ORDER[i] : 99;
                    if (!gpr(in.op[i]) || in.op[i].reg.num != want || reg_size(in.op[i].reg.cls) < 4 || (arg == 0xDE && !cls(a, RC_D))) return mismatch();
                }
                const int most = arg == 0xC8 || arg == 0xFA || arg == 0xFB || arg == 0xFE ? 3 : arg == 0xC9 || arg == 0xDF ? 2 : 1;
                if (n && n != most) return mismatch();
                if (n && addr_first && reg_size(a.reg.cls) * 8 != in.mode) p_addr = 0x67;
                if (!plain(1, 0x01)) return false;
                out.put((uint8_t)arg);
                return true;
            }
        }
        return mismatch();
    }

    bool mov(const Core& c) {
        const Operand &a = in.op[0], &d = in.op[1];
        int sz = c.size;
        const bool abs64 = c.kind == C_MOVABS;
        if (in.n != 2) return fail("number of operands mismatch for " + quoted());
        if (abs64 && in.mode != 64) return fail("`movabs' is only supported in 64-bit mode");
        for (int i = 0; i < 2; i++) { // control, debug and segment registers
            const Operand &s = in.op[i], &o = in.op[1 - i];
            const bool to = i == 1;
            if (cls(s, RC_CR) || cls(s, RC_DR)) {
                if (abs64 || !gpr(o) || reg_size(o.reg.cls) != (in.mode == 64 ? 8 : 4) || (sz && sz != reg_size(o.reg.cls))) return mismatch();
                return modrm(1, (cls(s, RC_CR) ? 0x20 : 0x21) + 2 * to, 0, s.reg.num, o);
            }
            if (cls(s, RC_SEG)) {
                if (abs64 || !rm(o) || (gpr(o) && reg_size(o.reg.cls) == 1) || (to && s.reg.num == 1) || (gpr(o) ? sz && sz != reg_size(o.reg.cls) : sz && sz != 2)) return mismatch();
                if (!to && gpr(o)) set_data(reg_size(o.reg.cls)); // the larger sizes clear the rest of the register
                return modrm(0, to ? 0x8E : 0x8C, 0, s.reg.num, o);
            }
        }
        if (!(rm(a) || imm(a)) || !rm(d) || (mem(a) && mem(d))) return mismatch();
        if (!(sz = size_of(sz, {&a, &d}))) return false;
        set_data(sz);
        // The accumulator has a form with a full address and no ModRM.
        const Operand* m = mem(a) ? &a : mem(d) ? &d : nullptr;
        const Operand& r = mem(a) ? d : a;
        const bool absolute = m && !m->base.cls && !m->index.cls;
        if (abs64 && m && !(absolute && gpr(r))) return mismatch();
        if (absolute && gpr(r) && r.reg.num == 0 && !cls(r, RC_BH) && (abs64 || in.mode != 64 || (m->val.is_const() && m->val.c != (int32_t)m->val.c))) {
            if (!prepare_mem(*m) || !plain(0, 0xA0 | (sz > 1) | (mem(d) ? 2 : 0), sz)) return false;
            const int an = in.mode / 8;
            if (m->val.is_const()) raw(m->val.c, an); else field(m->val, an, false);
            return true;
        }
        if (abs64 && m) return mismatch();
        if (abs64 && sz != 8) return mismatch();
        if (imm(a)) {
            if (gpr(d)) {
                const int64_t v = a.val.c;
                if (sz == 8 && (abs64 || (a.val.is_const() && v != (int32_t)v))) {
                    if (!plain(0, 0xB8, 8, &d)) return false;
                    if (a.val.is_const()) raw(v, 8); else field(a.val, 8, false);
                    return true;
                }
                if (sz == 8) return modrm(0, 0xC7, 8, 0, d) && put_imm(a, 8);
                return plain(0, sz == 1 ? 0xB0 : 0xB8, sz, &d) && put_imm(a, sz);
            }
            return modrm(0, 0xC6 | (sz > 1), sz, 0, d) && put_imm(a, sz);
        }
        if (abs64) return mismatch();
        if (mem(a) || in.load) return modrm(0, 0x8A | (sz > 1), sz, d.reg.num, a, sz > 2);
        return modrm(0, 0x88 | (sz > 1), sz, a.reg.num, d);
    }

    // movs, cmps, stos, lods, scas, ins and outs, with their operands written out or not
    bool string_op(int op, int sz) {
        const bool table_name = in.mn == "movsd" || in.mn == "cmpsd";
        if (table_name && in.n) return mismatch();
        if (op == 0xA4 && in.n == 2 && gpr(in.op[1]) && sz && sz < 8) return core(sz == 4 ? Core{C_MOVXD, 0, 8} : Core{C_MOVX, 0xBE, (uint8_t)(sz << 4)});
        if (in.n) {
            if (in.n != 2) return mismatch();
            // Which of the two is %rsi and which %rdi, or the accumulator, or the port
            const char* want = op == 0xA4 ? "sd" : op == 0xA6 ? "ds" : op == 0xAA ? "ad" : op == 0xAC ? "sa" : op == 0xAE ? "da" : op == 0x6C ? "pd" : "sp";
            for (int i = 0; i < 2; i++) {
                const Operand& o = in.op[i];
                if (want[i] == 'a') {
                    if (!gpr(o) || o.reg.num != 0 || cls(o, RC_BH) || (sz && sz != reg_size(o.reg.cls))) return mismatch();
                    sz = reg_size(o.reg.cls);
                } else if (want[i] == 'p') {
                    if (!is(o, RC_W, 2) && !(mem(o) && o.base.cls == RC_W && o.base.num == 2 && !o.index.cls && !o.has_disp)) return mismatch();
                } else {
                    if (!mem(o) || o.index.cls || (o.has_disp && !(o.val.is_const() && o.val.c == 0)) || o.base.cls < RC_W || o.base.cls > RC_Q || o.base.num != (want[i] == 's' ? 6 : 7)) return mismatch();
                    Operand m = o;
                    if (want[i] == 'd') { if (m.seg > 1) return fail("the segment of %rdi in " + quoted() + " is always %es"); m.seg = 0; }
                    if (!prepare_mem(m)) return false;
                }
            }
        }
        if (!sz) return fail("the operand size of " + quoted() + " is unknown");
        if (sz == 8 && in.mode != 64) return mismatch();
        set_data(sz);
        return plain(0, op | (sz > 1), sz);
    }

    // ---- x87 ----
    bool x87() {
        const std::string_view mn = in.mn;
        const Operand &a = in.op[0], &b = in.op[1];
        auto two = [&](int x, int y) { put_prefixes(); out.put((uint8_t)x); out.put((uint8_t)y); return true; };
        struct P { const char* mn; uint8_t a, b; };
        // The x87 instructions by the operands they take; the name is known if it is in one of them.
        auto lookup = [&](const auto& t) -> const P* { for (const P& p : t) if (mn == p.mn) { x87_name = true; return &p; } return nullptr; };
        static const P NONE[] = {{"fchs", 0xD9, 0xE0}, {"fabs", 0xD9, 0xE1}, {"ftst", 0xD9, 0xE4}, {"fxam", 0xD9, 0xE5}, {"fld1", 0xD9, 0xE8}, {"fldl2t", 0xD9, 0xE9}, {"fldl2e", 0xD9, 0xEA}, {"fldpi", 0xD9, 0xEB},
            {"fldlg2", 0xD9, 0xEC}, {"fldln2", 0xD9, 0xED}, {"fldz", 0xD9, 0xEE}, {"f2xm1", 0xD9, 0xF0}, {"fyl2x", 0xD9, 0xF1}, {"fptan", 0xD9, 0xF2}, {"fpatan", 0xD9, 0xF3}, {"fxtract", 0xD9, 0xF4}, {"fprem1", 0xD9, 0xF5},
            {"fdecstp", 0xD9, 0xF6}, {"fincstp", 0xD9, 0xF7}, {"fprem", 0xD9, 0xF8}, {"fyl2xp1", 0xD9, 0xF9}, {"fsqrt", 0xD9, 0xFA}, {"fsincos", 0xD9, 0xFB}, {"frndint", 0xD9, 0xFC}, {"fscale", 0xD9, 0xFD}, {"fsin", 0xD9, 0xFE}, {"fcos", 0xD9, 0xFF},
            {"fnop", 0xD9, 0xD0}, {"fxch", 0xD9, 0xC9}, {"fucompp", 0xDA, 0xE9}, {"fcompp", 0xDE, 0xD9}, {"faddp", 0xDE, 0xC1}, {"fmulp", 0xDE, 0xC9}, {"fsubp", 0xDE, 0xE1}, {"fsubrp", 0xDE, 0xE9}, {"fdivp", 0xDE, 0xF1}, {"fdivrp", 0xDE, 0xF9},
            {"fucom", 0xDD, 0xE1}, {"fucomp", 0xDD, 0xE9}, {"fcom", 0xD8, 0xD1}, {"fcomp", 0xD8, 0xD9}, {"fninit", 0xDB, 0xE3}, {"fnclex", 0xDB, 0xE2}, {"finit", 0xDB, 0xE3}, {"fclex", 0xDB, 0xE2}, {"fnstsw", 0xDF, 0xE0}, {"fstsw", 0xDF, 0xE0},
            {"fcomi", 0xDB, 0xF1}, {"fcomip", 0xDF, 0xF1}, {"fucomi", 0xDB, 0xE9}, {"fucomip", 0xDF, 0xE9}, {"fcompi", 0xDF, 0xF1}, {"fucompi", 0xDF, 0xE9},
            {"fadd", 0xDE, 0xC1}, {"fmul", 0xDE, 0xC9}, {"fsub", 0xDE, 0xE1}, {"fsubr", 0xDE, 0xE9}, {"fdiv", 0xDE, 0xF1}, {"fdivr", 0xDE, 0xF9}}; // the last ones pop, unlike with operands
            static const P MEM[] = {{"flds", 0xD9, 0}, {"fsts", 0xD9, 2}, {"fstps", 0xD9, 3}, {"fldenv", 0xD9, 4}, {"fldenvl", 0xD9, 4}, {"fldcw", 0xD9, 5}, {"fnstenv", 0xD9, 6}, {"fnstenvl", 0xD9, 6}, {"fnstcw", 0xD9, 7}, {"fstcw", 0xD9, 7}, {"fstenv", 0xD9, 6}, {"fstenvl", 0xD9, 6},
                {"fldl", 0xDD, 0}, {"fstl", 0xDD, 2}, {"fstpl", 0xDD, 3}, {"fnstsw", 0xDD, 7}, {"fstsw", 0xDD, 7}, {"fnsave", 0xDD, 6}, {"fnsavel", 0xDD, 6}, {"fsave", 0xDD, 6}, {"fsavel", 0xDD, 6}, {"frstor", 0xDD, 4}, {"frstorl", 0xDD, 4}, {"fldt", 0xDB, 5}, {"fstpt", 0xDB, 7},
                {"filds", 0xDF, 0}, {"fildl", 0xDB, 0}, {"fildll", 0xDF, 5}, {"fildq", 0xDF, 5}, {"fists", 0xDF, 2}, {"fistl", 0xDB, 2}, {"fistps", 0xDF, 3}, {"fistpl", 0xDB, 3}, {"fistpll", 0xDF, 7}, {"fistpq", 0xDF, 7},
                {"fisttps", 0xDF, 1}, {"fisttpl", 0xDB, 1}, {"fisttpll", 0xDD, 1}, {"fisttpq", 0xDD, 1}, {"fbld", 0xDF, 4}, {"fbstp", 0xDF, 6},
                {"fadds", 0xD8, 0}, {"fmuls", 0xD8, 1}, {"fcoms", 0xD8, 2}, {"fcomps", 0xD8, 3}, {"fsubs", 0xD8, 4}, {"fsubrs", 0xD8, 5}, {"fdivs", 0xD8, 6}, {"fdivrs", 0xD8, 7},
                {"faddl", 0xDC, 0}, {"fmull", 0xDC, 1}, {"fcoml", 0xDC, 2}, {"fcompl", 0xDC, 3}, {"fsubl", 0xDC, 4}, {"fsubrl", 0xDC, 5}, {"fdivl", 0xDC, 6}, {"fdivrl", 0xDC, 7},
                {"fiaddl", 0xDA, 0}, {"fimull", 0xDA, 1}, {"ficoml", 0xDA, 2}, {"ficompl", 0xDA, 3}, {"fisubl", 0xDA, 4}, {"fisubrl", 0xDA, 5}, {"fidivl", 0xDA, 6}, {"fidivrl", 0xDA, 7},
                {"fiadds", 0xDE, 0}, {"fimuls", 0xDE, 1}, {"ficoms", 0xDE, 2}, {"ficomps", 0xDE, 3}, {"fisubs", 0xDE, 4}, {"fisubrs", 0xDE, 5}, {"fidivs", 0xDE, 6}, {"fidivrs", 0xDE, 7}};
            static const P ONE[] = {{"fld", 0xD9, 0xC0}, {"fxch", 0xD9, 0xC8}, {"fst", 0xDD, 0xD0}, {"fstp", 0xDD, 0xD8}, {"ffree", 0xDD, 0xC0}, {"ffreep", 0xDF, 0xC0}, {"fucom", 0xDD, 0xE0}, {"fucomp", 0xDD, 0xE8}, {"fcom", 0xD8, 0xD0}, {"fcomp", 0xD8, 0xD8},
                {"fadd", 0xD8, 0xC0}, {"fmul", 0xD8, 0xC8}, {"fsub", 0xD8, 0xE0}, {"fsubr", 0xD8, 0xE8}, {"fdiv", 0xD8, 0xF0}, {"fdivr", 0xD8, 0xF8}, {"faddp", 0xDE, 0xC0}, {"fmulp", 0xDE, 0xC8}, {"fsubp", 0xDE, 0xE0}, {"fsubrp", 0xDE, 0xE8}, {"fdivp", 0xDE, 0xF0}, {"fdivrp", 0xDE, 0xF8},
                {"fcomi", 0xDB, 0xF0}, {"fcomip", 0xDF, 0xF0}, {"fcompi", 0xDF, 0xF0}, {"fucomi", 0xDB, 0xE8}, {"fucomip", 0xDF, 0xE8}, {"fucompi", 0xDF, 0xE8}};
            static const P TO0[] = {{"fadd", 0xD8, 0xC0}, {"fmul", 0xD8, 0xC8}, {"fsub", 0xD8, 0xE0}, {"fsubr", 0xD8, 0xE8}, {"fdiv", 0xD8, 0xF0}, {"fdivr", 0xD8, 0xF8},
                {"fcomi", 0xDB, 0xF0}, {"fcomip", 0xDF, 0xF0}, {"fcompi", 0xDF, 0xF0}, {"fucomi", 0xDB, 0xE8}, {"fucomip", 0xDF, 0xE8}, {"fucompi", 0xDF, 0xE8}, {"fcmovb", 0xDA, 0xC0}, {"fcmove", 0xDA, 0xC8}, {"fcmovbe", 0xDA, 0xD0}, {"fcmovna", 0xDA, 0xD0}, {"fcmovnae", 0xDA, 0xC0}, {"fcmovu", 0xDA, 0xD8},
                {"fcmovnb", 0xDB, 0xC0}, {"fcmovae", 0xDB, 0xC0}, {"fcmovne", 0xDB, 0xC8}, {"fcmovnbe", 0xDB, 0xD0}, {"fcmova", 0xDB, 0xD0}, {"fcmovnu", 0xDB, 0xD8}};
            static const P FROM0[] = {{"fadd", 0xDC, 0xC0}, {"fmul", 0xDC, 0xC8}, {"fsub", 0xDC, 0xE0}, {"fsubr", 0xDC, 0xE8}, {"fdiv", 0xDC, 0xF0}, {"fdivr", 0xDC, 0xF8},
                {"faddp", 0xDE, 0xC0}, {"fmulp", 0xDE, 0xC8}, {"fsubp", 0xDE, 0xE0}, {"fsubrp", 0xDE, 0xE8}, {"fdivp", 0xDE, 0xF0}, {"fdivrp", 0xDE, 0xF8}};
        const P *none = lookup(NONE), *memory = lookup(MEM), *one = lookup(ONE), *to0 = lookup(TO0), *from0 = lookup(FROM0);
        // The ones with an `fn` twin wait for pending exceptions first.
        for (const char* w : {"finit", "fclex", "fstsw", "fstcw", "fstenv", "fsave", "fstenvl", "fsavel", "fstenvs", "fsaves"}) if (mn == w) p_wait = 0x9B;
        if (in.n == 0) {
            if (none) return two(none->a, none->b);
            return false;
        }
        if (in.n == 1 && mem(a) && !a.star) {
            if (memory) return modrm(0, memory->a, 0, memory->b, a);
            return false;
        }
        if (in.n == 1 && is(a, RC_W, 0) && (mn == "fnstsw" || mn == "fstsw")) return two(0xDF, 0xE0);
        if (in.n == 1 && cls(a, RC_ST)) {
            if (one) return two(one->a, one->b + a.reg.num);
            return false;
        }
        if (in.n == 2 && cls(a, RC_ST) && cls(b, RC_ST)) {
            if (b.reg.num == 0 && to0) return two(to0->a, to0->b + a.reg.num);
            if (a.reg.num == 0 && from0) return two(from0->a, from0->b + b.reg.num);
        }
        return false;
    }

    // ---- the table ----
    static const char* parse_form(const char* p, const char* end, int len_index, Form& f, int& lens) {
        auto hex = [&](int digits) { int v = 0; while (digits--) { const char c = *p++; v = v * 16 + (c <= '9' ? c - '0' : c - 'a' + 10); } return v; };
        f = Form{};
        f.space = *p++;
        const char pp = *p++;
        f.pfx = pp == '6' ? 0x66 : pp == '3' || pp == 'p' ? 0xF3 : pp == '2' || pp == 'q' ? 0xF2 : 0;
        f.data16 = pp == 'p' || pp == 'q';
        f.map = *p++ - '0';
        p++;
        f.op = (uint8_t)hex(2);
        if (*p == '/') { f.digit = p[1] - '0'; p += 2; }
        if (*p == '+') { p++; while (*p != ':' && *p != 'W') f.after[f.nafter++] = hex(2); }
        if (*p == 'W') { f.w = true; p++; }
        p++;
        lens = 0;
        for (; *p != ':'; p++, lens++) if (lens == len_index) f.len = *p == '-' ? 0 : *p - '0';
        p++;
        while (p < end && *p != ' ' && *p != ':') {
            f.role[f.n] = *p++;
            uint32_t k = 0;
            for (; p < end && *p != ',' && *p != ' ' && *p != ':'; p++) {
                static const RegClass V[] = {RC_X, RC_Y, RC_Z};
                static const uint32_t VI[] = {K_VX, K_VY, K_VZ};
                switch (*p) {
                    case 'x': k |= 1u << RC_X; break; case 'y': k |= 1u << RC_Y; break; case 'z': k |= 1u << RC_Z; break;
                    case 'a': k |= 1u << V[f.len]; break;
                    case 'h': k |= 1u << V[f.len - 1]; break;
                    case 'e': k |= 1u << V[f.len - 2]; break;
                    case 'k': k |= 1u << RC_K; break; case 'n': k |= 1u << RC_MMX; break; case 't': k |= 1u << RC_TMM; break;
                    case 'b': k |= 1u << RC_B | 1u << RC_BH; break; case 'w': k |= 1u << RC_W; break; case 'd': k |= 1u << RC_D; break; case 'q': k |= 1u << RC_Q; break;
                    case 'm': k |= K_MEM; break; case 'i': k |= K_IMM; break; case '0': k |= 1u << RC_X; break;
                    case 'X': k |= K_VX; break; case 'Y': k |= K_VY; break; case 'Z': k |= K_VZ; break;
                    case 'A': k |= VI[f.len]; break; case 'H': k |= VI[f.len - 1]; break; case 'E': k |= VI[f.len - 2]; break;
                }
            }
            f.kinds[f.n++] = k;
            if (p < end && *p == ',') p++;
        }
        if (p < end && *p == ':') for (p++; p < end && *p != ' ';) {
            const char c = *p++;
            auto num = [&] { int v = 0; while (p < end && *p >= '0' && *p <= '9') v = v * 10 + *p++ - '0'; return v; };
            switch (c) {
                case 'K': f.need_mask = true; break; case 'k': f.mask = true; break; case 'z': f.zero = true; break; case 'r': f.round = true; break; case 's': f.sae = true; break;
                case 'c': f.commute = true; break; case 'B': f.bcast = f.bcast_size = num(); break; case 'b': f.bcast_size = num(); break; case '6': f.only64 = true; break; case 'S': f.store_pp = *p++; f.store_pp = f.store_pp == '6' ? 1 : f.store_pp == '3' ? 2 : f.store_pp == '2' ? 3 : 0; f.store_op = hex(2); break;
                case 'N': f.unit = num(); break; case 'F': f.unit = (16 << f.len) / num(); break;
            }
        }
        return p < end ? p + 1 : p;
    }

    static uint32_t kind_of(const Operand& o) {
        if (o.kind == Operand::RegOp) return 1u << o.reg.cls;
        if (o.kind == Operand::Imm) return K_IMM;
        return o.index.cls == RC_X ? K_VX : o.index.cls == RC_Y ? K_VY : o.index.cls == RC_Z ? K_VZ : K_MEM;
    }

    bool fits(const Form& f) const {
        if (f.n != in.n) return false;
        const bool evex = f.space == 'E';
        if (in.mode != 64) {
            if (f.only64) return false;
            for (int i = 0; i < f.n; i++) if (f.w && f.kinds[i] & 1u << RC_Q) return false; // its forms with memory are 64-bit too
        }
        if (f.space == 'v' && !in.vex) return false;
        if ((in.vex && f.space != 'V' && f.space != 'v') || (in.evex && !evex)) return false;
        if (in.rnd != RND_NONE && !(evex && (f.round ? in.rnd != RND_SAE || f.sae : f.sae && in.rnd == RND_SAE))) return false;
        bool masked = false;
        for (int i = 0; i < in.n; i++) {
            const Operand& o = in.op[i];
            if (!(kind_of(o) & f.kinds[i]) || o.star) return false;
            if (f.role[i] == 'f' && o.reg.num != 0) return false;
            if (!evex && ((o.kind == Operand::RegOp && o.reg.num > 15) || (mem(o) && o.index.num > 15))) return false;
            if (in.rnd != RND_NONE && mem(o)) return false;
            if (o.mask) {
                if ((!f.mask && !f.need_mask) || (o.zero && !f.zero)) return false;
                if (i != in.n - 1) return false;
                masked = true;
            } else if (o.zero) return false;
            if (o.bcast && !(evex && f.bcast && o.bcast * f.bcast == 16 << f.len)) return false;
        }
        return !f.need_mask || masked;
    }

    bool encode_form(const Form& f) {
        if (in.lock && in.mn != "cmpxchg8b" && in.mn != "cmpxchg16b") return fail(quoted() + " can't be locked");
        if (in.rep) return fail("`rep' can't be used with " + quoted());
        const Operand *r = nullptr, *m = nullptr, *v = nullptr, *is4 = nullptr, *im = nullptr;
        for (int i = 0; i < f.n; i++) {
            const Operand* o = &in.op[i];
            byte_reg(*o);
            switch (f.role[i]) { case 'r': r = o; break; case 'm': m = o; break; case 'v': v = o; break; case '4': is4 = o; break; case 'i': im = o; break; }
        }
        for (int i = 0; i < in.n; i++) if (in.mode != 64 && in.op[i].kind == Operand::RegOp && (in.op[i].reg.num > 7 || in.op[i].reg.cls == RC_Q)) return fail(quoted() + " needs 64-bit mode for these operands");
        if (m && mem(*m) && !prepare_mem(*m)) return false;
        const int reg = f.digit >= 0 ? f.digit : r ? r->reg.num : 0;
        const bool rip = m && mem(*m) && m->base.cls == RC_IP;
        const int b = !m || rip ? 0 : mem(*m) ? (m->base.cls ? m->base.num : 0) : m->reg.num, x = m && mem(*m) && m->index.cls ? m->index.num : 0;
        if (f.space == 'L') {
            if (in.mode == 16) for (int i = 0; i < in.n; i++) if (cls(in.op[i], RC_D) || (cls(in.op[i], RC_W) && f.pfx)) return fail(quoted() + " with these operands is not supported in 16-bit mode");
            if (in.data && (f.pfx || f.data16 || in.n)) return fail("this prefix can't be used with " + quoted());
            if (f.pfx == 0x66 || f.data16) p_data = 0x66;
            if (f.pfx > 0x66) p_rep = f.pfx;
            put_prefixes();
            if (!put_rex(f.w, reg, x, b)) return false;
            put_escape(out, f.map, f.op);
            for (int i = 0; i < f.nafter; i++) out.put((uint8_t)f.after[i]);
            if (m) { if (mem(*m)) { if (!put_mem(reg, *m, 1, 0)) return false; } else out.put(0xC0 | (reg & 7) << 3 | (b & 7)); }
            return !im || put_imm8(*im, true);
        }
        if (p_data || in.rex) return fail("this prefix can't be used with " + quoted());
        put_prefixes();
        const int pp = f.pfx == 0x66 ? 1 : f.pfx == 0xF3 ? 2 : f.pfx == 0xF2 ? 3 : 0;
        const int vreg = v ? v->reg.num : 0;
        if (f.space != 'E') {
            const bool regs_only = m && !mem(*m);
            int R = reg, V = vreg, B = b, op = f.op, vp = pp;
            // With the high register in the other field the two-byte prefix is enough.
            if (regs_only && B > 7 && !in.vex3 && !in.load && !in.store) {
                if (f.commute && v && V < 8) std::swap(V, B);
                else if (f.store_op >= 0 && R < 8) { std::swap(R, B); op = f.store_op; vp = f.store_pp; }
            }
            if (f.map == 1 && !f.w && !(x & 8) && !(B & 8) && !in.vex3) { out.put(0xC5); out.put((R & 8 ? 0 : 0x80) | (~V & 15) << 3 | f.len << 2 | vp); }
            else { out.put(0xC4); out.put((R & 8 ? 0 : 0x80) | (x & 8 ? 0 : 0x40) | (B & 8 ? 0 : 0x20) | f.map); out.put((f.w ? 0x80 : 0) | (~V & 15) << 3 | f.len << 2 | vp); }
            out.put((uint8_t)op);
            for (int i = 0; i < f.nafter; i++) out.put((uint8_t)f.after[i]);
            if (m) { if (mem(*m)) { if (!put_mem(R, *m, 1, 0)) return false; } else out.put(0xC0 | (R & 7) << 3 | (B & 7)); }
        } else {
            const Operand& d = in.op[in.n - 1];
            const bool regs_only = m && !mem(*m), vsib = m && mem(*m) && m->index.cls >= RC_X;
            const int hi_x = regs_only ? b >> 4 & 1 : x >> 3 & 1; // X is the fifth bit of a register in ModRM.rm
            const int hi_v = vsib ? x >> 4 & 1 : vreg >> 4 & 1;
            const bool bc = m && m->bcast;
            const int ll = in.rnd == RND_NONE ? f.len : in.rnd == RND_SAE ? 0 : in.rnd - RND_RN; // the length field holds the rounding
            out.put(0x62);
            out.put((reg & 8 ? 0 : 0x80) | (hi_x ? 0 : 0x40) | (b & 8 ? 0 : 0x20) | (reg & 16 && f.digit < 0 ? 0 : 0x10) | f.map);
            out.put((f.w ? 0x80 : 0) | (~vreg & 15) << 3 | 4 | pp);
            out.put((d.zero ? 0x80 : 0) | ll << 5 | (bc || in.rnd != RND_NONE ? 0x10 : 0) | (hi_v ? 0 : 8) | d.mask);
            out.put(f.op);
            if (m) { if (mem(*m)) { if (!put_mem(reg, *m, bc ? f.bcast_size : f.unit ? f.unit : 1, 0)) return false; } else out.put(0xC0 | (reg & 7) << 3 | (b & 7)); }
        }
        if (is4) { out.put((uint8_t)(is4->reg.num << 4)); return true; }
        return !im || put_imm8(*im, true);
    }

    bool table(std::string_view forms) {
        const char *p = forms.data(), *end = p + forms.size();
        while (p < end) {
            Form f;
            int lens = 1;
            const char* next = p;
            for (int l = 0; l < lens; l++) {
                next = parse_form(p, end, l, f, lens);
                if (fits(f)) return encode_form(f);
            }
            p = next;
        }
        return mismatch();
    }
};

// cmpltps, vcmpeq_oqpd, vpcmpnleud and pclmulhqlqdq are other names for cmpps $1 and so on.
inline bool expand_alias(std::string_view mn, std::string& base, int& imm) {
    static const char* const PRED[] = {"eq", "lt", "le", "unord", "neq", "nlt", "nle", "ord", "eq_uq", "nge", "ngt", "false", "neq_oq", "ge", "gt", "true",
        "eq_os", "lt_oq", "le_oq", "unord_s", "neq_us", "nlt_uq", "nle_uq", "ord_s", "eq_us", "nge_uq", "ngt_uq", "false_os", "neq_os", "ge_oq", "gt_oq", "true_us"};
    static const struct { const char* n; int v; } MORE[] = {{"eq_oq", 0}, {"lt_os", 1}, {"le_os", 2}, {"unord_q", 3}, {"neq_uq", 4}, {"nlt_us", 5}, {"nle_us", 6}, {"ord_q", 7}, {"nge_us", 9}, {"ngt_us", 10}, {"false_oq", 11}, {"ge_os", 13}, {"gt_os", 14}, {"true_uq", 15}};
    auto cut = [&](std::string_view s, size_t pre, size_t suf) { return s.substr(pre, s.size() - pre - suf); };
    const bool v = mn.size() > 6 && mn[0] == 'v';
    if (mn.size() > 5 && mn.substr(v, 3) == "cmp") {
        const std::string_view ty = mn.substr(mn.size() - 2), pr = cut(mn, 3 + v, 2);
        if (ty == "ps" || ty == "pd" || ty == "ss" || ty == "sd" || (v && (ty == "ph" || ty == "sh"))) {
            for (int i = 0; i < (v ? 32 : 8); i++) if (pr == PRED[i]) { base = std::string(v ? "vcmp" : "cmp") + std::string(ty); imm = i; return true; }
            if (v) for (const auto& m : MORE) if (pr == m.n) { base = "vcmp" + std::string(ty); imm = m.v; return true; }
        }
    }
    if (v && mn.substr(0, 5) == "vpcmp") {
        std::string_view ty = mn.substr(mn.size() - 1);
        if (ty == "b" || ty == "w" || ty == "d" || ty == "q") {
            std::string_view pr = cut(mn, 5, 1);
            const bool u = pr.size() > 2 && pr.back() == 'u';
            if (u) pr.remove_suffix(1);
            for (int i : {0, 1, 2, 4, 5, 6}) if (pr == PRED[i]) { base = "vpcmp" + std::string(u ? "u" : "") + std::string(ty); imm = i; return true; }
        }
    }
    const std::string_view pc = mn.substr(mn.size() && mn[0] == 'v');
    static const struct { const char* n; int v; } PC[] = {{"pclmullqlqdq", 0}, {"pclmulhqlqdq", 1}, {"pclmullqhqdq", 16}, {"pclmulhqhqdq", 17}};
    for (const auto& c : PC) if (pc == c.n) { base = std::string(pc.size() != mn.size() ? "v" : "") + "pclmulqdq"; imm = c.v; return true; }
    return false;
}

} // namespace insn_detail

inline bool known_mnemonic(std::string_view mn) {
    using namespace insn_detail;
    return core_table().count(mn) || form_table().count(mn);
}

// Encodes `in` into `out`. Returns false with out.err set if the instruction doesn't exist or doesn't take these operands.
inline bool encode_insn(const Insn& in, Code& out) {
    using namespace insn_detail;
    bool vec = false, deco = in.vex || in.evex || in.rnd != RND_NONE;
    for (int i = 0; i < in.n; i++) {
        const Operand& o = in.op[i];
        vec |= o.kind == Operand::RegOp && o.reg.cls >= RC_MMX && o.reg.cls <= RC_TMM;
        deco |= o.mask || o.zero || o.bcast;
        if (o.kind == Operand::RegOp && (o.reg.cls == RC_IP || (in.mode != 64 && (o.reg.cls == RC_Q || ((o.reg.cls <= RC_D || o.reg.cls >= RC_X) && o.reg.num > 7) || (o.reg.cls == RC_B && o.reg.num > 3))))) {
            out.err = "a register of `" + std::string(in.mn) + "' can't be used here";
            return false;
        }
    }
    const auto& forms = form_table();
    const auto f = forms.find(in.mn);
    if (!vec && !deco) {
        const auto c = core_table().find(in.mn);
        const bool in_both = c != core_table().end() && f != forms.end(); // movsd and cmpsd are string instructions only without operands
        if (c != core_table().end() && !(in_both && in.n && c->second.kind == C_STRING)) {
            Encoder e(in, out);
            const bool ok = e.core(c->second);
            if (!ok && out.err.empty()) e.mismatch();
            return ok;
        }
    }
    bool x87 = false;
    if (in.mn[0] == 'f') {
        Encoder e(in, out);
        if ((in.lock || in.rep) && f == forms.end()) return e.fail("this prefix can't be used with " + e.quoted());
        if (e.x87()) return true;
        if (!out.err.empty()) return false;
        x87 = e.x87_name;
    }
    if (f != forms.end()) return Encoder(in, out).table(f->second);
    std::string base;
    int imm = 0;
    if (in.n < 5 && expand_alias(in.mn, base, imm)) {
        Insn i2 = in;
        for (int k = in.n; k > 0; k--) i2.op[k] = in.op[k - 1];
        i2.op[0] = Operand{};
        i2.op[0].kind = Operand::Imm;
        i2.op[0].val.c = imm;
        i2.n++;
        i2.mn = base;
        return Encoder(i2, out).table(forms.at(base));
    }
    if (out.err.empty()) out.err = (core_table().count(in.mn) || x87 ? "operand type mismatch for `" : "no such instruction: `") + std::string(in.mn) + "'";
    return false;
}

} // namespace x86as
