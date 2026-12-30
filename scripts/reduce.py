#!/usr/bin/env python3
"""Shrinks a C program that hip-cc miscompiles, trying about 100 variants per GPU batch.

usage: reduce.py <file.c> [seconds] [gcc -I/-D options...]   (writes <file>.min.c)
A variant counts if gcc gives the same output with and without sanitizers, and hip-cc's differs.
"""
import os, re, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))
src, limit, flags = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 60, sys.argv[3:]
d = tempfile.mkdtemp(prefix="reduce_", dir=root + "/build")
ex = ThreadPoolExecutor(int(os.environ.get("JOBS", os.cpu_count())))
t_end = time.time() + limit
STRICT = ["-Werror=implicit-function-declaration", "-Werror=uninitialized", "-Werror=return-type", "-Werror=int-conversion", "-Werror=incompatible-pointer-types"]


def sh(cmd, t):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=d, errors="replace")
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return "timeout", "", ""


def expected(i):
    a = f"r{i}a"
    if sh(["gcc", "-O0", *STRICT, "-fwrapv", f"v{i}.c", "-o", a], 20)[0] != 0:
        return None
    ra = sh(["./" + a], 1)
    return ra[:2] if ra[0] == 0 and ra[1] else None


def defined(i, ra):
    """True if the program has no undefined behaviour that UBSan or ASan can see."""
    b = f"r{i}b"
    if sh(["gcc", "-w", "-O0", "-fsanitize=undefined,address", "-fno-sanitize-recover=all", f"v{i}.c", "-o", b], 20)[0] != 0:
        return False
    rb = sh(["./" + b], 3)
    return rb[:2] == ra


def interesting(variants):
    """Indices of the variants that still show the bug."""
    for i, v in enumerate(variants):
        open(f"{d}/v{i}.c", "w").write(v)
        if os.path.exists(f"{d}/v{i}.o"):
            os.remove(f"{d}/v{i}.o")
    # hip-cc first: it is by far the cheaper filter.
    names = [f"v{i}.c" for i in range(len(variants))]
    if sh([compiler, "--outdir", d, "--batch-size", "128", *names], 6)[0] != 0:
        if len(variants) == 1:
            return []
        h = len(variants) // 2
        return interesting(variants[:h]) + [h + k for k in interesting(variants[h:])]

    def one(i):
        g = f"g{i}"
        if sh(["gcc", "-w", f"v{i}.o", "-o", g, "-lm"], 10)[0] != 0:
            return None
        got = sh(["./" + g], 2)
        r = expected(i)
        return r if r is not None and got[:2] != r else None

    bad = [(i, r) for i, r in enumerate(ex.map(one, range(len(variants)))) if r]
    return [b[0] for b, ok in zip(bad, ex.map(lambda b: defined(*b), bad)) if ok]


def shrink(units, join):
    """Deletes runs of units, halving the length of the runs each time nothing more goes."""
    n = max(1, len(units) // 2)
    while time.time() < t_end:
        pos, shrunk = 0, False
        while pos < len(units) and time.time() < t_end:
            starts = list(range(pos, len(units), n))[:96]
            good = interesting([join(units[:s] + units[s + n:]) for s in starts])
            # Drop as many of the independent runs together as still shows the bug.
            while len(good) > 1:
                drop = set(x for g in good for x in range(starts[g], starts[g] + n))
                if interesting([join([u for i, u in enumerate(units) if i not in drop])]):
                    break
                good = good[: len(good) // 2]
            if good:
                drop = set(x for g in good for x in range(starts[g], starts[g] + n))
                units, shrunk = [u for i, u in enumerate(units) if i not in drop], True
            pos = starts[-1] + n - len(good) * n
        if n == 1 and not shrunk:
            break
        n = max(1, n // 2) if not shrunk or n > 8 else n
    return units


def top_level(text):
    """Splits a program into its top-level declarations."""
    out, cur, depth = [], "", 0
    for line in text.split("\n"):
        cur += line + "\n"
        code = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', "", line)
        depth += sum(code.count(c) for c in "({[") - sum(code.count(c) for c in ")}]")
        if depth == 0 and code.rstrip().endswith((";", "}")):
            out.append(cur)
            cur = ""
    return out + [cur] if cur.strip() else out


def simplify(text):
    """Replaces bracketed groups, calls and operands with simpler ones."""
    while time.time() < t_end:
        tok = re.findall(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|\w+|[^\w\s]+?|\s+', text)
        cand, stack = [], []
        for i, t in enumerate(tok):
            if t in "([{" and t.strip():
                stack.append(i)
            elif t in ")]}" and t.strip() and stack:
                s = stack.pop()
                pre, body, post = "".join(tok[:s]), "".join(tok[s + 1:i]), "".join(tok[i + 1:])
                if t == ")":
                    cand += [pre + "0" + post, pre + "1" + post, pre + body + post, pre + post]
                    if s and re.match(r"\w+$", tok[s - 1]):
                        cand += ["".join(tok[:s - 1]) + "0" + post, "".join(tok[:s - 1]) + "(" + body + ")" + post]
                elif t == "}":
                    cand += [pre + "{}" + post, pre + body + post, pre + ";" + post]
                else:
                    cand += [pre + post, pre + "[0]" + post]
            elif re.match(r"0x\w{3,}|\d{2,}\w*$", t):
                cand.append("".join(tok[:i]) + "1" + "".join(tok[i + 1:]))
        cand = sorted(set(c for c in cand if len(c) < len(text)), key=len)
        for k in range(0, len(cand), 96):
            good = interesting(cand[k:k + 96])
            if good:
                text = cand[k + good[0]]
                break
            if time.time() > t_end:
                break
        else:
            break
    return text


text = subprocess.run(["gcc", "-E", "-P", "-w", *flags, src], capture_output=True, text=True, check=True).stdout
if not interesting([text]):
    sys.exit("the bug does not show after preprocessing")
size = None
while size != len(text) and time.time() < t_end:
    size = len(text)
    text = "".join(shrink(top_level(text), "".join))
    text = "\n".join(shrink([l for l in text.split("\n") if l.strip()], "\n".join))
    text = simplify(text)
out = os.path.splitext(src)[0] + ".min.c"
open(out, "w").write(text + "\n")
shutil.rmtree(d)
print(f"{out}: {len(text)} bytes")
