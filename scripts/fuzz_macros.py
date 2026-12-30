#!/usr/bin/env python3
"""Compares how hip-cc and gcc expand random macros that refer to themselves and each other.

usage: fuzz_macros.py [first seed] [count]   (the environment variable HIP_CC picks the compiler)
Prints the smallest failing program. Spacing is ignored; gcc and hip-cc may differ there.
"""
import os, random, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))
first, count = (int(sys.argv[1]) if len(sys.argv) > 1 else 1), (int(sys.argv[2]) if len(sys.argv) > 2 else 200)
OBJ, FN = ["A", "B", "C", "D"], {"f": 1, "g": 1, "h": 2, "v": -1}


def arg(r, depth):
    n = r.choice([1, 1, 2, 3])
    return " ".join(piece(r, depth + 1, []) for _ in range(n))


def piece(r, depth, params):
    k = r.random()
    if params and k < 0.45:
        return r.choice(params)
    if k < 0.65 or depth > 3:
        return r.choice(OBJ + ["x", "y", "1", "+", "->", "."] + (list(FN) if r.random() < 0.4 else []))
    if k < 0.72:
        return "(" + arg(r, depth) + ")"
    f = r.choice(list(FN))
    n = FN[f] if FN[f] > 0 else r.choice([1, 2])
    return f + "(" + ", ".join(arg(r, depth) if not params else body(r, depth + 1, params) for _ in range(n)) + ")"


def body(r, depth, params):
    out = [piece(r, depth, params) for _ in range(r.choice([1, 2, 2, 3]))]
    if params and r.random() < 0.15:
        out.append(r.choice(params) + "##" + r.choice(params + ["A", "z"]))
    if params and r.random() < 0.1:
        out.append("#" + r.choice(params))
    return " ".join(out)


def program(seed):
    r = random.Random(seed)
    src = ["#include <stdio.h>", "#define S_(...) #__VA_ARGS__", "#define S(...) S_(__VA_ARGS__)"]
    for m in OBJ:
        if r.random() < 0.85:
            src.append(f"#define {m} {body(r, 1, [])}")
    for m, n in FN.items():
        ps = ["p", "q"][:n] if n > 0 else ["__VA_ARGS__"]
        if r.random() < 0.9:
            src.append(f"#define {m}({', '.join(ps) if n > 0 else '...'}) {body(r, 1, ps)}")
    src.append("int main(void) {")
    src += [f"    puts(S({arg(r, 0)}));" for _ in range(6)]
    return "\n".join(src + ["    return 0;", "}"]) + "\n"


d = tempfile.mkdtemp(prefix="macros_", dir=root + "/build")
seeds = range(first, first + count)
for s in seeds:
    open(f"{d}/m{s}.c", "w").write(program(s))


def reference(s):
    r = subprocess.run(["gcc", "-w", "-fmax-errors=1", f"{d}/m{s}.c", "-o", f"{d}/r{s}"], capture_output=True)
    return subprocess.run([f"{d}/r{s}"], capture_output=True, text=True).stdout if r.returncode == 0 else None


def ours(s):
    if not os.path.exists(f"{d}/o/m{s}.o") or subprocess.run(["gcc", f"{d}/o/m{s}.o", "-o", f"{d}/g{s}"], capture_output=True).returncode:
        return "no object"
    return subprocess.run([f"{d}/g{s}"], capture_output=True, text=True, timeout=5).stdout


with ThreadPoolExecutor(4) as ex:
    ref = {s: o for s, o in zip(seeds, ex.map(reference, seeds)) if o is not None}
    files = [f"{d}/m{s}.c" for s in ref]
    for i in range(0, len(files), 100):
        subprocess.run([compiler, "--outdir", d + "/o", "--batch-size", "100", *files[i:i + 100]], capture_output=True, timeout=30)
    got = dict(zip(ref, ex.map(ours, ref)))
norm = lambda t: re.sub(r"[ \t]+", "", t)
bad = [s for s in ref if norm(ref[s]) != norm(got[s])]
if bad:
    s = min(bad, key=lambda s: len(program(s)))
    print(f"seed {s}:\n{program(s)}")
    for a, b in zip(ref[s].split("\n"), got[s].split("\n")):
        if norm(a) != norm(b):
            print(f"  gcc:   {a}\n  hip-cc: {b}")
print(f"{len(bad)} bad of {len(ref)} (seeds {bad[:20]})")
shutil.rmtree(d)
sys.exit(bool(bad))
