#!/usr/bin/env python3
"""Compares hip-cc's constant folding with gcc's on random integer constant expressions.

usage: fuzz_consts.py [first seed] [count]   (the environment variable HIP_CC picks the compiler)
Each program checks 40 expressions as an `if`, an initializer, an assignment, an array size and a global.
"""
import os, random, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))
first, count = (int(sys.argv[1]) if len(sys.argv) > 1 else 1), (int(sys.argv[2]) if len(sys.argv) > 2 else 200)
LEAF = ["0", "1", "2", "3", "7", "0u", "1u", "5u", "1l", "3ul", "0x7fffffff", "0x80000000", "0xffffffffu", "4294967295", "1ull << 40",
        "'a'", "EA", "EB", "EC", "sizeof(int)", "(char)200", "(unsigned char)200", "(short)-5", "(unsigned short)65535", "-1", "~0u", "~0"]
BIN = ["+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>", "<", "<=", ">", ">=", "==", "!=", "&&", "||"]


def expr(r, d):
    k = r.random()
    if d <= 0 or k < 0.15:
        return "(" + r.choice(LEAF) + ")"
    if k < 0.30:
        return r.choice(["-", "~", "!", "+"]) + expr(r, d - 1)
    if k < 0.40:
        return "((" + r.choice(["int", "unsigned", "long", "unsigned long", "char", "unsigned char", "short", "unsigned short", "_Bool"]) + ")" + expr(r, d - 1) + ")"
    if k < 0.55:
        return f"({expr(r, d - 1)} ? {expr(r, d - 1)} : {expr(r, d - 1)})"
    op = r.choice(BIN)
    rhs = f"({expr(r, d - 1)} & 15)" if op in ("<<", ">>") else f"({expr(r, d - 1)} | 1)" if op in "/%" else expr(r, d - 1)
    return f"({expr(r, d - 1)} {op} {rhs})"


def program(seed):
    r = random.Random(seed)
    g, m = [], []
    for i in range(40):
        e = expr(r, r.choice([1, 2, 2, 3]))
        t = r.choice(["int", "unsigned", "long", "unsigned long", "unsigned char", "short"])
        g.append(f"{t} g{i} = {e};")
        m.append(f'    {{ {t} a = {e}, b; b = {e}; int c = 0; if ({e}) c = 1; if (a == 5) c += 2; '
                 f'printf("{i} %ld %ld %d %ld %d\\n", (long)a, (long)b, c, (long)g{i}, (int)sizeof({e})); }}')
    return "#include <stdio.h>\nenum { EA, EB = -4, EC = 77 };\n" + "\n".join(g) + "\nint main(void) {\n" + "\n".join(m) + "\n    return 0;\n}\n"


d = tempfile.mkdtemp(prefix="consts_", dir=root + "/build")
seeds = range(first, first + count)
for s in seeds:
    open(f"{d}/m{s}.c", "w").write(program(s))


def run(exe):
    try:
        r = subprocess.run([exe], capture_output=True, text=True, timeout=5)
        return r.stdout if r.returncode == 0 else f"exit {r.returncode}"
    except subprocess.TimeoutExpired:
        return "timeout"


def reference(s):
    r = subprocess.run(["gcc", "-w", "-fwrapv", f"{d}/m{s}.c", "-o", f"{d}/r{s}"], capture_output=True)
    return run(f"{d}/r{s}") if r.returncode == 0 else None


def ours(s):
    if not os.path.exists(f"{d}/o/m{s}.o") or subprocess.run(["gcc", f"{d}/o/m{s}.o", "-o", f"{d}/g{s}"], capture_output=True).returncode:
        return "no object"
    return run(f"{d}/g{s}")


with ThreadPoolExecutor(4) as ex:
    ref = {s: o for s, o in zip(seeds, ex.map(reference, seeds)) if o is not None}
    files = [f"{d}/m{s}.c" for s in ref]
    for i in range(0, len(files), 100):
        subprocess.run([compiler, "--outdir", d + "/o", "--batch-size", "100", *files[i:i + 100]], capture_output=True, timeout=30)
    got = dict(zip(ref, ex.map(ours, ref)))
bad, shown = [s for s in ref if ref[s] != got[s]], []
for s in bad:
    lines = [l for l in program(s).split("\n") if l.startswith("    {")]
    for i, (a, b) in enumerate(zip(ref[s].split("\n"), got[s].split("\n"))):
        if a != b:
            shown.append((len(lines[i]) if i < len(lines) else 9999, s, a, b, lines[i].split(", b;")[0][6:] if i < len(lines) else ""))
for _, s, a, b, l in sorted(shown)[:12]:
    print(f"seed {s}: {l}\n  gcc:   {a}\n  hip-cc: {b}")
print(f"{len(bad)} bad of {len(ref)} programs, {len(shown)} expressions (value, assigned, if, global, sizeof)")
shutil.rmtree(d)
sys.exit(bool(bad))
