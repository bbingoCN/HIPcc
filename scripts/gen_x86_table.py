#!/usr/bin/env python3
"""Writes src/host_x86_table.inc, the encodings of the SIMD, mask, bit-manipulation and system
instructions that host_x86_insn.hpp doesn't spell out itself.

The table is measured, not typed in: every mnemonic is given to GNU as with every plausible mix of
operand kinds, and the bytes that come back show which field each operand went into. Only this script
needs GNU as; run it again after adding a mnemonic. usage: gen_x86_table.py [output file] [-v]

One line per mnemonic: name, then one word per form, in the order they have to be tried:
    <space><prefix><map>.<opcode>[/<digit>][+<bytes after the opcode>][W]:<lengths>:<operands>[:<attributes>]
space      L legacy, V VEX, v VEX only on request ({vex}), E EVEX
prefix     0, 6 (66), 3 (F3), 2 (F2)
lengths    the vector lengths there is a form for, out of 0 1 2 (128, 256, 512 bits), or - outside VEX and EVEX
operands   <role><kinds>, separated by commas, in AT&T order
  role     r ModRM.reg, m ModRM.rm, v vvvv, 4 register in the immediate, i immediate byte, f fixed (not encoded)
  kinds    x y z vectors of 128 256 512 bits; a full, h half, e quarter, o eighth of the form's length;
           k mask, n MMX, b w d q general registers of 1 2 4 8 bytes, m memory, i immediate,
           X Y Z A H E memory with a vector index
attributes k masks allowed, K masks allowed and required, z zeroing allowed, r rounding, s sae,
           B<n> one memory element may be repeated once per n bytes of the length, b<n> its size if that isn't n,
           6 only in 64-bit mode, N<n> unit of the short displacement, F<n> the same as a fraction of
           the length, c the two sources may be swapped, S<prefix><opcode> the store form for registers
"""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

OUT = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-v" else os.path.dirname(os.path.abspath(__file__)) + "/../src/host_x86_table.inc"
TMP = tempfile.mkdtemp(prefix="gentab")

# Spelled out in host_x86_insn.hpp, because the choice of a form depends on more than the kinds of the operands.
CORE = set("""add or adc sbb and sub xor cmp test mov movabs xchg xadd cmpxchg lea inc dec not neg mul imul div idiv rol ror rcl rcr shl sal shr sar
shld shrd bt bts btr btc bsf bsr push pop call jmp ret lret ljmp lcall enter leave int in out nop bswap movs cmps scas stos lods ins outs xlat movzx movsx movsxd
movsb movsw movsl movsq movzb movzw loop loope loopne loopz loopnz pushf popf iret sysret sysexit data16 data32 addr16 addr32 lock rep repe repne repz repnz rex
rex64 bnd notrack str sldt smsw lar lsl lss lfs lgs lds les bound arpl wait movb movl movw addb addl addq addw andb andq andw notb notq mulb rolq rorq subb btw
cs ds es fs gs ss xacquire xrelease pusha popa pushaw into aaa aad aam aas daa das salc ud2a ud2b retf rets retfw cmovs
cbtw cbw cwtl cwde cltq cdqe cwtd cwd cltd cdq cqto cqo sgdt sidt lgdt lidt clr""".split())
# Extensions left out: APX, 3DNow!, XOP, FMA4, LWP, TBM, Knights Landing, AVX10.2, AMX beyond the basic tiles, VIA PadLock.
SKIP = re.compile(r"ccmp|ctest|cfcmov|push2|pop2|pushp|popp|jmpabs|setzu|imulzu|pf[a-z]|pi2f|pswapd|pavgusb|pmulhrw$|femms|vpcom[a-oq-z]|vpcom[a-z]*[bwdq]$|vprot|vpsh[al][bwdq]$|vf(n?m)(add|sub)(sub|add)?[ps][sd]$|"
                  r"vfrcz|vpcmov|vpperm|vpmac|vpmadcs|vph(add|sub)[bwdu][a-z]*(bd|bq|bw|dq|wd|wq|ubd|ubq|ubw|udq|uwd|uwq)$|vpermil2|bl[cs]|t1mskc|tzmsk|llwpcb|slwpcb|lwp|extrq|insertq|movnts[sd]|"
                  r"vexp2|vr(cp|sqrt)28|v(gather|scatter)pf|v?p?4f|vp4dp|prefetchrst2|movrs|vmovrs|.*bf16|.*bf8|.*hf8|.*bf162?ps|.*ibs|.*iubs|.*sis?$|.*dqs|.*qqs|vcomx|vucomx|vminmax|vmpsadbwx|vmovw?x|vdpphps|"
                  r"vaesdecx|t(cmm|tcmm|ttrans|trans|tdp|mm|tmm|cvt|conj|2rpnt|dp|ile[lms]o)|tilezero|v?sm[34]rnds4x|xcrypt|xsha|xstore|montmul|padlock|ccs_|bnd|clzero_|movdb|movdw|movqb|movqw|vmgexit_|"
                  r"cmp(eq|lt|le|unord|neq|nlt|nle|ord)|vcmp[a-z]+_|vcmp(eq|lt|le|unord|neq|nlt|nle|ord|nge|ngt|false|ge|gt|true)|vp?cmp(eq|lt|le|neq|nlt|nle)(u[bwdq]|[a-z]*_)|v?pclmul[lh]q|rex|f(?!xsave|xrstor)|e?monitor_|pcommit|"
                  r"j[a-z]+$|set[a-z]+$|cmov[a-z]+$|incssp_|urdmsr|uwrmsr|mov(lb|lw|sdb|sdw|swb|ssb)|ax?or$|a(add|and)$|cvt.*x$_|vbitrev|sha512|psw|.*z$_")
KEEP = set("blsr blsi blsmsk blsrl blsrq blsil blsiq blsmskl blsmskq movq setssbsy fxsave fxsave64 fxrstor fxrstor64 vpcompressb vpcompressw vpcompressd vpcompressq vpshldd vpshufb vpshufd clts invd cvtsi2ss cvtsi2sd cvtsd2si cvtss2si cvttsd2si cvttss2si vcvtsi2ss vcvtsi2sd vcvtsd2si vcvtss2si vcvttsd2si vcvttss2si vcvtusi2sd vcvtusi2ss vcvtsd2usi vcvtss2usi vcvttsd2usi vcvttss2usi vcmpps vcmppd vcmpss vcmpsd vcmpph vcmpsh cmpps cmppd cmpss cmpsd vsha512msg1 vsha512msg2 vsha512rnds2 tileloadd tileloaddt1 tilestored tilerelease ldtilecfg sttilecfg tilezero vmovw vcvtsh2si vcvtsi2sh vcvttsh2si vcvtsh2usi vcvttsh2usi vcvtusi2sh cldemote movdiri movdir64b".split())


def names():
    """Every string in the program and its library whose tail the assembler takes for a mnemonic."""
    s = set(KEEP)
    text = subprocess.run(["strings", "-n2", subprocess.run(["which", "as"], capture_output=True, text=True).stdout.strip()], capture_output=True, text=True).stdout
    for w in set(re.findall(r"[a-z][a-z0-9_]+", text)):
        if len(w) <= 20:
            s |= {w[i:] for i in range(len(w) - 1) if w[i].isalpha()}
    s |= {n + x for n in list(s) for x in "lq" if re.fullmatch(r"v?cvt(t?s[sdh]2u?si|u?si2s[sdh])|ptwrite|crc32|popcnt|[lt]zcnt|adcx|adox|movnti|movbe|fxsave|fxrstor|bzhi|bextr|andn|pdep|pext|mulx|[sr]arx|sh[lr]x|rorx|bls[ir]|blsmsk|rdrand|rdseed|movd|sgdt|sidt|lgdt|lidt|sysenter|invlpg|vmread|vmwrite|vmptrld|xsave|umwait", n)}
    s |= {n + x for n in ("crc32", "popcnt", "lzcnt", "tzcnt", "movbe", "rdrand", "rdseed") for x in "bw"}
    s = {n for n in s if n not in CORE and not (n[-1] in "bwlq" and n[:-1] in CORE and n not in KEEP) and (n in KEEP or not SKIP.match(n))}
    s = sorted(s)
    bad = errors(s)[0]
    return [n for i, n in enumerate(s) if "no such instruction" not in bad.get(i, "")]


def errors(lines, tag="e", head=""):
    f = f"{TMP}/{tag}.s"
    open(f, "w").write(head.replace("\n", ";") + "\n".join(lines) + "\n")
    r = subprocess.run(["as", "--64", f, "-o", f + ".o"], capture_output=True, text=True).stderr
    bad = {}
    for m in re.finditer(r"\.s:(\d+): (?:Error|Warning): (.*)", r):
        bad.setdefault(int(m[1]) - 1, m[2])
    return bad, f


def encode(lines, tag="c", head=""):
    """Bytes for each line, or None if the assembler refuses or warns."""
    if not lines:
        return []
    bad, _ = errors(lines, tag, head)
    good = [i for i in range(len(lines)) if i not in bad]
    out = [None] * len(lines)
    f = f"{TMP}/{tag}.s"
    open(f, "w").write(head + "".join(f".balign 32,0\n.byte 2f-1f\n1: {lines[i]}\n2:\n" for i in good))
    r = subprocess.run(["as", "--64", f, "-o", f + ".o"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:500]
    subprocess.run(["objcopy", "-O", "binary", "-j", ".text", f + ".o", f + ".bin"], check=True)
    b = open(f + ".bin", "rb").read()
    for n, i in enumerate(good):
        out[i] = b[n * 32 + 1:n * 32 + 1 + b[n * 32]]
    return out


def par(fn, lines, tag):
    n = max(1, (len(lines) + 5) // 6)
    parts = [lines[i:i + n] for i in range(0, len(lines), n)]
    with ThreadPoolExecutor(6) as ex:
        return [x for r in ex.map(lambda p: fn(p[1], f"{tag}{p[0]}"), enumerate(parts)) for x in r]


# Operand i gets register REG[i], so that the number found in a field tells the operand. %rax is the base of memory operands.
REG = [1, 2, 3, 6, 7]
R64, R32, R16, R8 = (dict(zip(REG, n.split())) for n in ("rcx rdx rbx rsi rdi", "ecx edx ebx esi edi", "cx dx bx si di", "cl dl bl sil dil"))


def opnd(c, i, high=0):
    r = REG[i] + high
    return {"x": f"%xmm{r}", "y": f"%ymm{r}", "z": f"%zmm{r}", "k": f"%k{REG[i]}", "n": f"%mm{REG[i]}", "t": f"%tmm{REG[i]}", "i": "$0x12", "m": "(%rax)", "X": "(%rax,%xmm5,1)", "Y": "(%rax,%ymm5,1)", "Z": "(%rax,%zmm5,1)", "0": "%xmm0"}.get(c) \
        or "%" + {"q": R64, "d": R32, "w": R16, "b": R8}[c][REG[i]]


def text(mn, ops, pre="", high=0, last="", mem=None):
    o = [mem if mem and c == "m" else opnd(c, i, high) for i, c in enumerate(ops)]
    return f"{pre}{mn} " + ", ".join(o) + last


def tuples():
    A = "ixyzknqdwbmXYZ"
    yield ""
    yield from A
    yield from (a + b for a in A for b in A if a + b not in ("mm",))
    yield from (a + b + c for a in "ixyzkqd0mX" for b in A for c in "xyzknqdwbmXYZ" if (a != "0" or b in "xm" and c == "x") and (b == "m") + (c == "m") + (a == "m") < 2 and not (c in "wbn" and a != "i"))
    yield from (a + b + c + d for a in "ixy" for b in "xyzmqd" for c in "xyz" for d in "xyzkm" if not (b == "m" and d == "m"))


class Enc:
    pass


def apx(e, mn):
    """Whether this is a form with 32 general registers of an older instruction."""
    return e.space == "E" and (e.map == 4 or mn[0] != "v")


def decode(b, ops):
    e = Enc()
    e.space, e.pp, e.w, e.l, e.digit, e.after, p, rr, xx = "L", "0", 0, "-", None, b"", 0, 0, 0
    vv = None
    e.bz = 0
    if b[0] in (0xC4, 0xC5) :
        e.space = "V"
        if b[0] == 0xC5:
            e.map, x, p = 1, b[1], 2
        else:
            e.map, x, p = b[1] & 31, b[2], 3
            e.w = x >> 7
        e.pp, e.l, vv = "0632"[x & 3], x >> 2 & 1, 15 - (x >> 3 & 15)
    elif b[0] == 0x62:
        e.space, e.map, p = "E", b[1] & 7, 4
        e.w, e.pp, e.l, vv = b[2] >> 7, "0632"[b[2] & 3], b[3] >> 5 & 3, (15 - (b[2] >> 3 & 15))
    else:
        while b[p] in (0x66, 0xF2, 0xF3) and p + 1 < len(b):
            if b[p] == 0x66 and e.pp in "32":   # 66 as an operand size next to a mandatory prefix
                e.pp = {"3": "p", "2": "q"}[e.pp]
            elif e.pp == "6":
                e.pp = {0xF3: "p", 0xF2: "q"}[b[p]]
            else:
                e.pp = {0x66: "6", 0xF2: "2", 0xF3: "3"}[b[p]]
            p += 1
        if b[p] & 0xF0 == 0x40:
            e.w, p = b[p] >> 3 & 1, p + 1
        e.map = 0
        if b[p] == 0x0F:
            e.map, p = 1, p + 1
            if b[p] in (0x38, 0x3A):
                e.map, p = (2 if b[p] == 0x38 else 3), p + 1
    e.opc, p = b[p], p + 1
    regs = {REG[i]: i for i, c in enumerate(ops) if c not in "imXYZ0"}
    memi = [i for i, c in enumerate(ops) if c in "mXYZ"]
    e.role = ["?"] * len(ops)
    for i, c in enumerate(ops):
        if c == "0":
            e.role[i] = "f"
    used = set()
    if not memi and not regs and "i" not in ops:   # nothing to encode: keep the rest as it is
        e.after = b[p:]
        return e
    if p < len(b) and not (ops == "i"):
        m, p = b[p], p + 1
        mod, reg, rm = m >> 6, m >> 3 & 7, m & 7
        if memi:
            e.role[memi[0]] = "m"
            if mod == 3 or rm not in (0, 4):
                return None
            if rm == 4:
                p += 1
            if mod == 1:
                p += 1
            if mod == 2:
                p += 4
        else:
            if mod != 3 or rm not in regs:
                return None
            e.role[regs[rm]] = "m"
            used.add(rm)
        if vv:   # before ModRM.reg, which may hold a digit that looks like this register
            if vv not in regs or vv in used:
                return None
            e.role[regs[vv]] = "v"
            used.add(vv)
        if reg in regs and reg not in used:
            e.role[regs[reg]] = "r"
            used.add(reg)
        else:
            e.digit = reg
    elif vv:
        return None
    rest = b[p:]
    left = [i for i, r in enumerate(e.role) if r == "?"]
    for i in left:
        if ops[i] == "i":
            if rest != b"\x12":
                return None
            e.role[i], rest = "i", b""
        elif len(rest) == 1 and rest[0] >> 4 == REG[i]:
            e.role[i], rest = "4", b""
        elif ops[i] in "xm" and REG[i] == 0:
            e.role[i] = "f"
        else:
            return None
    e.after = rest
    if e.after and (memi or regs):
        return None
    return e


def main():
    mns = names()
    tups = list(dict.fromkeys(tuples()))
    small, big = [t for t in tups if len(t) < 3], [t for t in tups if len(t) >= 3]
    lines = [(m, t) for m in mns for t in small] + [(m, t) for m in mns if re.match(r"v|k|p|s|b|a|m|r|cmp|d|round|insert|extract|gf|i|x", m) for t in big if len(t) == 3 or m[0] == "v"]
    print(len(mns), "mnemonics,", len(lines), "probes", file=sys.stderr)
    forms = {}   # (mn, ops, wanted space) -> Enc
    enc = par(encode, [text(m, t) for m, t in lines], "p")
    valid = [(l, b) for l, b in zip(lines, enc) if b]
    odd = []
    for (m, t), b in valid:
        e = decode(b, t)
        if e is None or apx(e, m):
            odd.append((m, t, b.hex()))
            continue
        forms[m, t, "D"] = e
    v = [l for l, b in valid if (l[0], l[1], "D") in forms and forms[l[0], l[1], "D"].space != "L"]
    for pre, want in (("{evex} ", "E"), ("{vex} ", "V")):
        for (m, t), b in zip(v, par(encode, [text(m, t, pre) for m, t in v], "v")):
            if b and forms[m, t, "D"].space != want:
                e = decode(b, t)
                if e and not apx(e, m) and e.space == want:
                    forms[m, t, want] = e
    if "-v" in sys.argv:
        print("\n".join(f"left out: {m} {t} {h}" for m, t, h in odd), file=sys.stderr)
    # What else a form allows.
    keys = list(forms)
    probes, where = [], []

    def ask(k, what, line):
        probes.append(line)
        where.append((k, what))
    for k in keys:
        e, (m, t, s) = forms[k], k
        e.attr = {}
        pre = {"E": "{evex} ", "V": "{vex} "}.get(e.space, "") if s != "D" else ""
        if e.space == "E":
            for last, w in (("{%k7}", "k"), ("{%k7}{z}", "z")):
                ask(k, w, text(m, t, pre, last=last))
            if "m" in t:
                for n in (2, 4, 8, 16, 32):
                    ask(k, ("B", n), text(m, t, pre, mem="64(%rax){1to" + str(n) + "}"))
                ask(k, "N", text(m, t, pre, mem="64(%rax)"))
            if any(c in "XYZ" for c in t):
                ask(k, "N", text(m, t, pre).replace("(%rax", "64(%rax"))
            if "m" not in t:
                o = text(m, t, "").split(" ", 1)[1]
                imm = o.startswith("$")
                head, tail = (o.split(", ", 1) if imm else ("", o))
                for x, w in (("{rn-sae}", "r"), ("{sae}", "s")):
                    ask(k, w, f"{pre}{m} " + (head + ", " if imm else "") + x + ", " + tail)
            if "k" not in e.attr and s == "D":
                pass
        if e.space == "V" and "m" in e.role and "m" not in t:
            i = e.role.index("m")
            if t[i] in "xy":
                o = [opnd(c, j) for j, c in enumerate(t)]
                o[i] = re.sub(r"\d+", "9", o[i])
                ask(k, "hi", f"{pre}{m} " + ", ".join(o))
    for (k, w), b in zip(where, par(encode, probes, "a")):
        if not b:
            continue
        e = forms[k]
        if w == "N":
            e.attr["N"] = 64 // b[-1 if "i" not in k[1] else -2] if b[5] >> 6 == 1 else 0
        elif w == "hi":
            if b[0] == 0xC5:   # the two-byte prefix: something was swapped
                e.attr["c" if b[2] == e.opc else "S"] = f"{'0632'[b[1] & 3]}{b[2]:02x}"
        elif isinstance(w, tuple):
            e.attr["B"] = (16 << e.l) // w[1]
            e.attr["b"] = 64 // b[-1 if "i" not in k[1] else -2]
        elif w == "r":
            e.attr["r"] = 1
        elif w == "s" and "r" not in e.attr:
            e.attr["s"] = 1
        else:
            e.attr[w] = 1
    # Which ones 32-bit code can use too
    keys = [k for k in forms if "q" not in k[1]]
    for k, b in zip(keys, encode([text(k[0], k[1], {"E": "{evex} ", "V": "{vex} "}[k[2]] if k[2] != "D" else "").replace("%rax", "%eax").replace("%sil", "%al").replace("%dil", "%al") for k in keys], "m", ".code32\n")):
        if not b:
            forms[k].attr["6"] = 1
    print(len(forms), "forms;", len(odd), "left out:", "list them with -v", file=sys.stderr)
    # A mask is mandatory if the form without one was refused: ask for the gathers and scatters.
    masked = [(m, t) for m, t in lines if re.match(r"v[p]?(gather|scatter)", m) and 1 < len(t) < 3 and any(c in "XYZ" for c in t)]
    for (m, t), b, n in zip(masked, encode([text(m, t, last="{%k7}") if t[1] in "xyz" else text(m, t).replace("1)", "1){%k7}") for m, t in masked]), encode([text(m, t, last="{%k7}").replace("(%rax", "64(%rax") if t[1] in "xyz" else text(m, t).replace("(%rax", "64(%rax").replace("1)", "1){%k7}") for m, t in masked])):
        if b:
            e = decode(b, t)
            e.attr = {"K": 1, "N": 64 // n[-1]}
            forms[m, t, "D"] = e
    # Forms that only differ in a register or memory at the same place are one.
    out = {}
    order = {t: i for i, t in enumerate(tups)}
    for (m, t, s), e in sorted(forms.items(), key=lambda f: (f[0][0], {"D": 0, "V": 1, "E": 1}[f[0][2]], order[f[0][1]])):
        sp = "v" if s == "V" else e.space
        head = f"{sp}{e.pp}{e.map}.{e.opc:02x}" + (f"/{e.digit}" if e.digit is not None else "") + ("+" + e.after.hex() if e.after else "") + ("W" if e.w else "")
        out.setdefault(m, []).append([head, e.l, list(zip(e.role, t)), dict(e.attr)])
    n = 0
    with open(OUT, "w") as f:
        f.write("// Written by scripts/gen_x86_table.py, which explains the format. Don't edit.\n")
        for m, rows in out.items():
            words = merge(rows)
            n += len(words)
            f.write(f'"{m} {" ".join(words)}\\n"\n')
    print(len(out), "mnemonics,", n, "words,", os.path.getsize(OUT), "bytes", file=sys.stderr)


VLEN = {"x": 0, "y": 1, "z": 2, "X": 0, "Y": 1, "Z": 2}


def merge(rows):
    # 1. register and memory at the ModRM.rm operand
    done = []
    for head, l, ops, attr in rows:
        kinds = [(r, c) for r, c in ops]
        for d in done:
            if d[0] == head and d[1] == l and len(d[2]) == len(kinds) and [r for r, _ in d[2]] == [r for r, _ in kinds]:
                diff = [i for i in range(len(kinds)) if d[2][i][1] != kinds[i][1]]
                if len(diff) == 1 and kinds[diff[0]][0] == "m" and "m" in (kinds[diff[0]][1] + d[2][diff[0]][1]) and len(kinds[diff[0]][1] + d[2][diff[0]][1]) == 2:
                    if all(d[3].get(x) == attr.get(x) for x in "kz6"):
                        d[2][diff[0]] = ("m", (d[2][diff[0]][1] + kinds[diff[0]][1]).replace("m", "") + "m")
                        d[3].update(attr)
                        break
        else:
            done.append([head, l, kinds, dict(attr)])
    # 2. the same thing at another vector length
    groups, res = [], []
    for head, l, ops, attr in done:
        if l == "-":
            res.append((head, "-", ops, attr))
            continue

        def rel(c):
            if c not in VLEN:
                return c
            d = l - VLEN[c]
            return ("AHEO" if c in "XYZ" else "aheo")[d] if d >= 0 else c
        ro = [(r, "".join(rel(c) for c in k)) for r, k in ops]
        ra = {k: v for k, v in attr.items() if k != "N"}
        if attr.get("N"):
            full, fix = ("F", (16 << l) // attr["N"]) if attr["N"] <= 16 << l else ("N", attr["N"]), ("N", attr["N"])
        else:
            full = fix = None
        for g in groups:
            if g["head"] == head and g["ops"] == ro and g["attr"] == ra and l not in g["ls"] and (full in g["scale"] or fix in g["scale"]):
                g["ls"].append(l)
                g["scale"] = [s for s in g["scale"] if s in (full, fix)]
                break
        else:
            g = dict(head=head, ops=ro, attr=ra, ls=[l], scale=[full, fix])
            groups.append(g)
            res.append(g)
    words = []
    for g in res:
        if isinstance(g, tuple):
            head, ls, ops, attr = g
            sc = None
        else:
            head, ops, attr, sc = g["head"], g["ops"], g["attr"], g["scale"][-1]
            ls = "".join(str(x) for x in sorted(g["ls"]))
        a = "".join(x for x in "Kkzrsc6" if attr.get(x)) + (f"B{attr['B']}" if attr.get("B") else "") + (f"b{attr['b']}" if attr.get("B") and attr["b"] != attr["B"] else "") + (f"S{attr['S']}" if attr.get("S") else "") + (f"{sc[0]}{sc[1]}" if sc else "")
        words.append(f"{head}:{ls}:" + ",".join(r + k for r, k in ops) + (f":{a}" if a else ""))
    return words


main()
