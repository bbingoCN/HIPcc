#!/usr/bin/env python3
"""Differential fuzzing with csmith: hip-cc's programs must print the same checksum as gcc's.

usage: fuzz.py <csmith build dir> <csmith source dir> [first seed] [count] [csmith options...]
Failing programs are kept in build/fuzz/<seed>.c. Set HIP_CC to test another binary.
"""
import os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
build, src = map(os.path.abspath, sys.argv[1:3])
first = int(sys.argv[3]) if len(sys.argv) > 3 else 1
count = int(sys.argv[4]) if len(sys.argv) > 4 else 100
opts = sys.argv[5:] or ["--max-funcs", "5", "--max-block-depth", "3", "--max-expr-complexity", "6"]
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))
d = root + "/build/fuzz"
obj = d + "/obj"
os.makedirs(obj, exist_ok=True)
inc = ["-I" + src + "/runtime", "-I" + build + "/runtime"]
csmith = next(p + "/csmith" for p, _, f in os.walk(build) if "csmith" in f)


def sh(cmd, t=10):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=d)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return "timeout", "", ""


def reference(seed):
    """Generates a program and returns its checksum line, or None if gcc cannot judge it."""
    if sh([csmith, "--seed", str(seed), "-o", f"{seed}.c", *opts])[0] != 0:
        return None
    outs = []
    for o in ("-O0", "-O1"):
        if sh(["gcc", "-w", o, "-fwrapv", "-fno-strict-aliasing", *inc, f"{seed}.c", "-o", f"{seed}{o}"], 30)[0] != 0:
            return None
        outs.append(sh([f"./{seed}{o}"], 2)[:2])
        os.remove(f"{d}/{seed}{o}")
    return outs[0] if outs[0] == outs[1] and outs[0][0] == 0 else None


def check(seed):
    o = f"{obj}/{seed}.o"
    if not os.path.exists(o) or os.path.getsize(o) == 0:
        return "no object"
    rc, _, err = sh(["gcc", "-w", o, "-o", f"{seed}.gpu", "-lm"])
    if rc:
        return "link: " + err.strip().split("\n")[0][-150:]
    r = sh([f"./{seed}.gpu"], 5)
    os.remove(f"{d}/{seed}.gpu")
    return None if r[:2] == ref[seed] else f"exit {r[0]}, {r[1].strip()[-40:] or 'no output'}; gcc: {ref[seed][1].strip()[-30:]}"


t0 = time.time()
with ThreadPoolExecutor(os.cpu_count()) as ex:
    seeds = list(range(first, first + count))
    ref = {s: r for s, r in zip(seeds, ex.map(reference, seeds)) if r}
    t1 = time.time()
    for s in ref:
        if os.path.exists(f"{obj}/{s}.o"):
            os.remove(f"{obj}/{s}.o")
    rc, _, err = sh([compiler, "--outdir", obj, "--batch-size", "128", *inc, *[f"{s}.c" for s in ref]], 60)
    t2 = time.time()
    bad = {s: b for s, b in zip(ref, ex.map(check, ref)) if b}
if rc != 0:
    print("compiler:", rc, err.strip()[-300:])
for s, b in list(bad.items())[:25]:
    print(s, b)
for s in seeds:
    if s not in bad and os.path.exists(f"{d}/{s}.c"):
        os.remove(f"{d}/{s}.c")
print(f"{len(bad)} bad of {len(ref)} programs (generate and gcc {t1 - t0:.0f}s, hip-cc {t2 - t1:.1f}s, run {time.time() - t2:.0f}s)")
sys.exit(bool(bad) or rc != 0)
