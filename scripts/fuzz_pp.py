#!/usr/bin/env python3
"""Compares the preprocessor with gcc's on random files: tokens of -E, and whether a file is an error.

usage: fuzz_pp.py [first seed] [count] [hip-cc options...]   (the environment variable HIP_CC picks the compiler)
Prints the first differences. The files stay in build/pp_fuzz.*, one directory per run.
"""
import os, random, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))
OBJ, FN = ["A", "B", "C", "D"], {"f": 1, "g": 1, "h": 2, "v": -1, "w": -2, "z": 0}  # -n: n - 1 named parameters and ...
NUM, NUM_FN = ["K", "M", "N"], {"i": 1, "j": 2}  # macros for #if: their bodies are expressions
INT = ["0", "1", "2", "7", "0x10", "010", "0b11", "1u", "3ul", "-1", "0xffffffffffffffff", "9223372036854775807", "'a'", "'\\377'", "'\\n'", "'ab'", "L'\\x99'"]


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.line = 0

    def ws(self, inside=False):
        """Space between two tokens, sometimes in an unusual form."""
        k = self.r.random()
        if k < 0.86: return " "
        if k < 0.90: return " /* c, ( \" */ "
        if k < 0.93: return " \\\n"
        if k < 0.95: return "\t"
        if inside: return " "
        return self.r.choice(["\n", " // x ) ,\n", " /* a\n b */ ", " // y \\\n z\n"])

    def atom(self, params):
        r = self.r
        if params and r.random() < 0.5: return r.choice(params)
        return r.choice(OBJ + ["x", "yy", "1", "2.5e+3", "+", "-", "->", ".", "<:", "%>", "...", '"s\\"("', "'\\''", "é", "__LINE__", "__COUNTER__", "0x1e", "L"] +
                        (list(FN) if r.random() < 0.3 else []))

    def seq(self, d, params, inside):
        return self.ws(inside).join(self.piece(d + 1, params, inside) for _ in range(self.r.choice([0, 1, 1, 2, 3]) if d else self.r.choice([1, 2, 3])))

    def piece(self, d, params, inside):
        r = self.r
        k = r.random()
        if k < 0.6 or d > 3: return self.atom(params)
        if k < 0.68: return "(" + self.seq(d, params, inside) + ")"
        f = r.choice(list(FN))
        n = FN[f] if FN[f] >= 0 else max(-FN[f] - 1, r.choice([0, 1, 2, 3]))
        if FN[f] > 0 and r.random() < 0.01: n += r.choice([-1, 1])  # an error
        return f + (self.ws(inside) if r.random() < 0.1 else "") + "(" + ("," + (" " if r.random() < 0.8 else "")).join(self.seq(d, params, inside) for _ in range(n)) + ")"

    def body(self, params, variadic):
        r = self.r
        out = []
        for _ in range(r.choice([0, 1, 1, 2, 3, 4])):
            k = r.random()
            if params and k < 0.10: out.append(r.choice(params) + r.choice(["##", " ## "]) + r.choice(params + ["x", "1"]))
            elif params and k < 0.18: out.append("#" + r.choice(params))
            elif variadic and k < 0.34: out.append("__VA_OPT__(" + self.seq(1, params, True) + ")")
            elif variadic and k < 0.40: out.append("x, ##__VA_ARGS__")
            else: out.append(self.piece(1, params, True))
        return self.ws(True).join(out)

    def define(self):
        r = self.r
        n = r.choice(OBJ + list(FN))
        if n in OBJ: return f"#{r.choice(['', '', ' '])}define {n} {self.body([], False)}\n"
        k = FN[n]
        ps = ["p", "q", "r"][:k] if k >= 0 else ["p", "q"][:-k - 1]
        va = k < 0
        return f"#define {n}({', '.join(ps + ['...'] * va)}) {self.body(ps + ['__VA_ARGS__'] * va, va)}\n"

    def number(self, params, d=0):
        """An expression for the body of a macro, not always with the parentheses it should have."""
        r = self.r
        k = r.random()
        if d > 2 or k < 0.35: return r.choice(["1", "2", "7", "0x10", "3u", "undefined_name"] + NUM + params * 3)
        if k < 0.45: return r.choice("-~!") + self.number(params, d + 1)
        if k < 0.65:
            f = r.choice(list(NUM_FN))
            return f + r.choice(["(", " ("]) + ", ".join(self.number(params, d + 1) for _ in range(NUM_FN[f])) + ")"
        text = f"{self.number(params, d + 1)} {r.choice(['+', '-', '*', '<<', '>>', '<', '>=', '==', '&', '|', '&&', '||'])} {self.number(params, d + 1)}"
        if params and r.random() < 0.7: text = re.sub(r"\b[pq]\b", r"(\g<0>)", text)
        return f"({text})" if r.random() < 0.8 else text

    def define_number(self):
        n = self.r.choice(NUM + list(NUM_FN))
        params = ["p", "q"][:NUM_FN.get(n, 0)]
        return f"#undef {n}\n#define {n}{'(' + ', '.join(params) + ')' if params else ''} {self.number(params)}\n"

    def cond(self, d=0):
        r = self.r
        k = r.random()
        if r.random() < 0.3: return self.number([], d)
        if d > 3 or k < 0.3: return r.choice(INT + OBJ + ["undefined_name", "__LINE__", "__INCLUDE_LEVEL__"])
        if k < 0.42: return r.choice(["defined A", "defined(B)", "!defined C", "defined f", "defined __FILE__", "defined(__has_include)"])
        if k < 0.46: return r.choice(["__has_include(<stdio.h>)", '__has_include("no/such.h")', "__has_attribute(packed)", "__has_attribute(__nope__)", "f(1)", "h(1, 2)", "z()"])
        if k < 0.56: return r.choice("-~!+") + " " + self.cond(d + 1)
        if k < 0.64: return "(" + self.cond(d + 1) + ")"
        if k < 0.70: return f"({self.cond(d + 1)} ? {self.cond(d + 1)} : {self.cond(d + 1)})"
        return f"({self.cond(d + 1)} {r.choice(['+', '-', '*', '/', '%', '<<', '>>', '<', '>', '<=', '>=', '==', '!=', '&', '|', '^', '&&', '||', '&&', '||'])} {self.cond(d + 1)})"

    def text(self):
        return self.ws().join(self.piece(0, [], False) for _ in range(self.r.choice([1, 2, 4, 6]))) + " ;\n"

    def block(self, d=0):
        r = self.r
        out = []
        for _ in range(r.choice([2, 4, 7])):
            k = r.random()
            if r.random() < 0.2: out.append(self.define_number())
            if k < 0.42: out.append(self.define())
            elif k < 0.75: out.append(self.text())
            elif k < 0.79: out.append("#undef " + r.choice(OBJ + list(FN)) + "\n")
            elif k < 0.82: out.append(r.choice(["#line 77\n", '#line 1000 "o\\"ther.y"\n', '# 5 "m.h"\n', "#\n", "#pragma GCC diagnostic push\n", "%: define A 5\n", "/* c */ #define B 6\n"]))
            elif k < 0.84: out.append(r.choice(["__FILE__ __BASE_FILE__ __INCLUDE_LEVEL__;\n", '#include "inc.h"\n', "#define HDR <inc2.h>\n#include HDR\n"]))
            elif k < 0.848: out.append(r.choice(["#error no 'way\n", "#nonsense\n", "#include <no/such.h>\n", "#else\n", "#define 3\n", "#if\n#endif\n", "#warning careful\n"]))
            elif d < 3:
                out.append(f"#if {self.cond()}\n" if r.random() < 0.8 else f"#if{r.choice(['', 'n'])}def {r.choice(OBJ)}\n")
                out.append(self.block(d + 1))
                for _ in range(r.choice([0, 0, 1, 2])): out += [r.choice([f"#elif {self.cond()}\n", f"#elifdef {r.choice(OBJ)}\n"]), self.block(d + 1)]
                if r.random() < 0.5: out += ["#else // e\n", self.block(d + 1)]
                out.append("#endif /* x */\n")
        return "".join(out)


TOKEN = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[^\W\d][\w$]*|\.?\d(?:[eEpP][+-]|[\w.])*|->|\.\.\.|<:|%>|[^\s\w]')


def tokens(text):
    # gcc keeps the pragmas it doesn't act on, and has its own way to write names with UTF-8.
    text = re.sub(r"\\U([0-9a-f]{8})", lambda m: chr(int(m[1], 16)), text).replace("<:", "[").replace("%>", "}").replace('"./', '"')
    return TOKEN.findall(re.sub(r"(?m)^\s*#.*$", "", text))


if __name__ == "__main__":
    first, count = (int(sys.argv[1]) if len(sys.argv) > 1 else 1), (int(sys.argv[2]) if len(sys.argv) > 2 else 300)
    d = tempfile.mkdtemp(prefix="pp_fuzz.", dir=root + "/build")
    open(d + "/inc.h", "w").write("__INCLUDE_LEVEL__ __FILE__ __LINE__ __COUNTER__ A f(1);\n#ifdef A\n#undef A\n#else\n#define A from_inc\n#endif\n")
    open(d + "/inc2.h", "w").write("#ifndef INC2_H\n#define INC2_H\n#include \"inc.h\"\nonce __BASE_FILE__;\n#endif\n")
    opts = ["-I.", "-w", *sys.argv[3:]]
    names = [f"t{s}.c" for s in range(first, first + count)]
    for s, n in zip(range(first, first + count), names):
        text = Gen(s).block()
        # gcc expands the variable arguments once more for __VA_OPT__, which __COUNTER__ shows.
        open(f"{d}/{n}", "w").write(text.replace("__VA_OPT__" if s % 2 else "__COUNTER__", "x") + f"\nEND_{s};\n")

    def reference(n):
        r = subprocess.run(["gcc", "-std=gnu17", "-E", "-P", *opts, n], cwd=d, capture_output=True, text=True, errors="replace")
        return (tokens(r.stdout), "") if r.returncode == 0 else (None, r.stderr)

    def batch(b):
        r = subprocess.run(["timeout", "40", compiler, "-E", "-P", *opts, *b], cwd=d, capture_output=True, text=True, errors="replace")
        return r.stdout, r.stderr, r.returncode

    with ThreadPoolExecutor(3) as ex:
        ref = dict(zip(names, ex.map(reference, names)))
    out, err, rc = "", "", 0
    # A file with an error shows its text too, perhaps without the mark at its end, so these run on their own.
    good, wrong = [n for n in names if ref[n][0] is not None], [n for n in names if ref[n][0] is None]
    for i, group in [(i, good[i:i + 100]) for i in range(0, len(good), 100)] + [(names.index(n), [n]) for n in wrong]:
        o, e, c = batch(group)
        if c == 0 or group[0] not in wrong: out += o
        err, rc = err + e, max(rc, c)
        other = [x for x in e.splitlines() if not re.match(r'[^\s:]+:\d+: ', x)]  # out of memory and the like
        if c not in (0, 1) or other: print(f"batch {i}: exit code {c}\n" + "\n".join(other[-5:]))
    got, start = {}, 0
    for m in re.finditer(r"END_(\d+)\s*;", out):
        got[f"t{m[1]}.c"] = tokens(out[start:m.end()])
        start = m.end()
    bad = 0
    for n in names:
        a, b = ref[n][0], got.get(n)
        if a == b: continue
        bad += 1
        if bad > 6: continue
        mine = "\n".join([x for x in err.splitlines() if x.startswith(n) or "inc" in x][:2])
        if a is None or b is None: print(f"{n}: gcc {'fails: ' + ref[n][1][:300] if a is None else 'accepts it'}; hip-cc {'accepts it' if b is not None else 'fails: ' + mine}")
        else:
            k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            print(f"{n}: token {k}\n  gcc:   {' '.join(a[max(0, k - 8):k + 8])}\n  hip-cc: {' '.join(b[max(0, k - 8):k + 8])}")
    print(f"{count} files, {sum(v[0] is None for v in ref.values())} with errors, {bad} differ ({d})")
    sys.exit(bad > 0)
