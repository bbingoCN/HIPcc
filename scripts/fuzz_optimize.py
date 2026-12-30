#!/usr/bin/env python3
"""Random programs for the optimizer: with it, without it and with clang they must print the same.

They are made of what is hard for the assignment of registers: many variables in use at once, some of them with
their address taken, volatile or narrow, loops, goto, switch, setjmp, calls and a lot of inline assembly.

usage: fuzz_optimize.py [first seed] [count]
Failing programs are kept in build/fuzz_optimize/<seed>.c. Set HIP_CC to test another binary.
"""
import os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
first = int(sys.argv[1]) if len(sys.argv) > 1 else 1
count = int(sys.argv[2]) if len(sys.argv) > 2 else 200
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))
d = root + "/build/fuzz_optimize"

HEAD = """#include <setjmp.h>
typedef unsigned char u8; typedef unsigned short u16; typedef unsigned u32; typedef unsigned long long u64;
typedef signed char s8; typedef short s16; typedef int s32; typedef long long s64;
int printf(const char *, ...);
#define NOINLINE __attribute__((noinline))
#define INLINE static inline __attribute__((always_inline))
struct pair { u32 a; u16 b; u64 c; };
u64 sum = 1; u32 g0 = 7; u64 g1 = 9; volatile u32 gv = 3;
NOINLINE static void mix(u64 v) { sum = (sum ^ v) * 0x100000001b3ull; sum ^= sum >> 29; }
"""
KEPT = ["rbx", "r12", "r13", "r14", "r15"]


class Prog:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.funcs = []  # (name, number of parameters)
        self.n = 0

    def fresh(self, p="v"):
        self.n += 1
        return f"{p}{self.n}"

    def one(self, *xs):
        return self.r.choice(xs)

    def const(self):
        return self.one("0", "1", "2", "3", "5u", "13", "100", "255u", "256", "4096", "0x7fffffff", "0x80000000u", "0xffffffffu", "0x123456789abull", "~0ull", str(self.r.randrange(1 << 20)))

    # An expression without undefined behaviour: everything is computed as u64 or u32.
    def expr(self, s, depth=0):
        k = self.r.randrange(12) if depth < 3 else self.r.randrange(4)
        if k < 3 and s.vars:
            return self.r.choice(s.vars)
        if k == 3 or not s.vars:
            return self.const()
        a, b = self.expr(s, depth + 1), self.expr(s, depth + 1)
        t = self.one("(u64)", "(u64)", "(u32)")
        if k < 7:
            return f"({t}{a} {self.one('+', '-', '*', '&', '|', '^')} {t}{b})"
        if k == 7:
            return f"({t}{a} {self.one('<<', '>>')} ({b} & {self.one('7', '31')}))"
        if k == 8:
            return f"({t}{a} {self.one('/', '%')} ({t}{b} | 1))"
        if k == 9:
            return f"({self.one('', '(s64)', '(s32)', '(u8)', '(s8)', '(u16)', '(s16)')}{a} {self.one('<', '>', '==', '!=', '<=', '>=')} {b})"
        if k == 10:
            return f"({a} ? (u64){b} : (u64){self.expr(s, depth + 1)})" if self.r.random() < .5 else f"({a} {self.one('&&', '||')} {b})"
        return f"{self.one('(s32)', '(u8)', '(s16)', '(u32)', '(s8)', '!', '~(u64)')}{a}"

    # The order of two calls in one expression is not defined, so there is never more than one.
    def value(self, s):
        if not self.funcs or self.r.random() < .75:
            return self.expr(s)
        f, n = self.r.choice(self.funcs)
        return f"{f}({', '.join(self.expr(s, 2) for _ in range(n))})"

    def decl(self, s):
        v = self.fresh()
        t = self.one("u32", "u64", "u64", "s32", "s64", "u32", "u8", "s8", "u16", "s16")
        out = f"{'volatile ' if self.r.random() < .06 else ''}{t} {v} = {self.value(s)};"
        s.vars.append(v)
        s.own.append(v)
        return out

    def clobbers(self, taken=()):
        c = [x for x in KEPT if x not in taken and self.r.random() < .3]
        kill = "".join(f"\\n\\txorl %%{ {'rbx': 'ebx'}.get(x, x + 'd') }, %%{ {'rbx': 'ebx'}.get(x, x + 'd') }" for x in c)
        return kill, "".join(f', "{x}"' for x in c)

    # Statements with asm. The operands are variables of their own, so that their types are right.
    def asm(self, s):
        x, y, z = self.fresh("x"), self.fresh("x"), self.fresh("x")
        k = self.r.randrange(17)
        t, q, l = self.one(("u32", "", "l"), ("u64", "", "q"))
        pre = f"{t} {x} = {self.expr(s)}, {y} = {self.expr(s)}; "
        kill, cl = self.clobbers()
        use = f" mix({x}); mix({y});"
        if s.own and self.r.random() < .6:
            use = f" {self.r.choice(s.own)} ^= {self.one(x, y)};" + use
        reg = self.one("r", "r", "b", "a", "c", "d", "S", "D")
        taken = {"b": ("rbx",)}.get(reg, ())
        if k == 0:
            return pre + f'asm("{self.one("add", "sub", "xor", "or", "and")}{l} %1, %0" : "+{reg}"({x}) : "{self.one("r", "m", "rm", "g", "er")}"({y}) : "cc");' + use
        if k == 1:
            kill, cl = self.clobbers(taken)
            return pre + f'asm("add{l} %1, %0{kill}" : "+&{reg}"({x}) : "r"({y}) : "cc"{cl});' + use
        if k == 2:
            return pre + f'asm("add{l} %1, %0{kill}" : "+m"({x}) : "r"({y}) : "cc"{cl});' + use
        if k == 3:
            return pre + f'asm{self.one("", " volatile")}("xchg{l} %0, %1" : "+r"({x}), "+{reg}"({y}));' + use
        if k == 4:
            return f'u64 {x} = {self.expr(s)}, {y} = {self.expr(s)}, {z}; asm("mulq %3{kill}" : "=a"({x}), "=d"({z}) : "0"({x}), "r"({y}) : "cc"{cl}); mix({z});' + use
        if k == 5:
            return pre + f'_Bool {z}; asm("cmp{l} %2, %1" : "=@cc{self.one("b", "e", "ne", "a", "s", "l", "g")}"({z}) : "r"({x}), "{self.one("r", "m")}"({y})); if ({z}) mix(5);' + use
        if k == 6:
            return pre + f'asm("" : "+{self.one("r", "m", "rm", reg)}"({x}));' + use
        if k == 7:
            return pre + f'asm volatile("" : : "r"({x}) : "memory");' + use
        if k == 8:
            r = self.one("rbx", "r12", "r13", "r14", "r15", "r8", "rdi", "r10")
            return pre + f'{{ register u64 {z} asm("{r}") = {x}; asm("addq $3, %0" : "+r"({z})); {x} = {z}; }}' + use
        if k == 9:
            return pre + f'asm("mov{l} %2, %0\\n\\tadd{l} %3, %0\\n\\tmov{l} %3, %1{kill}" : "=&r"({x}), "=&r"({y}) : "r"({x}), "r"({y}) : "cc"{cl});' + use
        if k == 10:
            return pre + f'asm("movb %b1, %b0\\n\\tmovzwl %w0, %k0" : "+q"({x}) : "q"({y}));' + use
        if k == 11:
            return pre + f'asm("add{l} %1, %0" : "+r"({x}) : "i"({self.r.randrange(1 << 20)}) : "cc");' + use
        if k == 12:
            return f'double {x} = (u32){self.expr(s)}, {y} = (u16){self.expr(s)}; asm("addsd %1, %0{kill}" : "+x"({x}) : "x"({y}) : "cc"{cl}); mix((u64){x});'
        if k == 13:
            return pre + f'asm volatile("{kill[2:]}" : : : "cc"{cl});'.replace('"\\t', '"') + use if kill else pre + use
        # asm goto
        lab = self.fresh("lab")
        out = self.r.random() < .6
        if not out:
            return pre + f'asm goto("cmp{l} %1, %0{self.keep_flags(kill)}\\n\\tj{self.one("b", "e", "ne", "g")} %l[{lab}]" : : "r"({x}), "r"({y}) : "cc"{cl} : {lab}); mix(1); {lab}:;' + use
        return pre + f'asm goto("sub{l} %1, %0{self.keep_flags(kill)}\\n\\tj{self.one("b", "e", "ne", "s")} %l[{lab}]" : "+&{reg}"({x}) : "r"({y}) : "cc"{self.clobbers_for(kill, taken)} : {lab}); mix(2); {lab}:;'.replace("%%ebx", "%%ebx") + use

    def keep_flags(self, kill):
        return "".join(p.replace("xorl", "movl $0,").split(", %%")[0] + ", %%" + p.split(", %%")[1] if p else "" for p in self.split_kill(kill))

    @staticmethod
    def split_kill(kill):
        return ["\\n\\t" + p for p in kill.split("\\n\\t") if p]

    def clobbers_for(self, kill, taken):
        return "".join(f', "{x}"' for x in KEPT if {"rbx": "ebx"}.get(x, x + "d") in kill and x not in taken)

    def block(self, s, depth, n):
        s = Scope(s)
        out = []
        for _ in range(n):
            out.append(self.stmt(s, depth))
        return "{ " + "\n".join(out) + " }"

    def stmt(self, s, depth):
        k = self.r.randrange(20)
        r = self.r
        if k < 3 or not s.vars:
            return self.decl(s)
        if k < 7 and s.own:
            return f"{r.choice(s.own)} {self.one('=', '+=', '-=', '^=', '|=', '&=', '*=')} {self.value(s)};"
        if k < 11:
            return self.wrap_asm(s)
        if k == 11:
            return f"mix({self.value(s)});"
        if depth >= 3:
            return f"{self.one('g0', 'g1', 'gv')} = {self.expr(s)};"
        if k == 12:
            return f"if ({self.expr(s)}) {self.block(s, depth + 1, r.randrange(1, 4))}" + (f" else {self.block(s, depth + 1, r.randrange(1, 4))}" if r.random() < .5 else "")
        if k in (13, 14):
            i = self.fresh("i")
            c = Scope(s)
            c.vars.append(i)
            extra = f"if ({self.expr(c)}) {self.one('break', 'continue')};" if r.random() < .4 else ""
            return f"for ({self.one('int', 'u64', 'u8')} {i} = 0; {i} < {r.randrange(1, 9)}; {i}++) {{ {extra} {self.block(c, depth + 1, r.randrange(1, 4))} }}"
        if k == 15:
            return f"switch ({self.expr(s)} & 7) {{ " + " ".join(f"case {c}: {self.block(s, depth + 1, 1)} {self.one('break;', '')}" for c in r.sample(range(8), r.randrange(1, 6))) + f" default: {self.block(s, depth + 1, 1)} }}"
        if k == 16 and s.own:
            p, v = self.fresh("p"), r.choice(s.own)
            return f"{{ typeof({v}) *{p} = &{v}; *{p} += {self.expr(s)}; {self.block(s, depth + 1, 1)} mix(*{p}); }}"
        if k == 17:
            p = self.fresh("st")
            return f"{{ struct pair {p} = {{ {self.expr(s)}, {self.expr(s)}, {self.expr(s)} }}, {p}c = {p}; {p}c.{self.one('a', 'b', 'c')} ^= {self.expr(s)}; mix({p}.a + {p}c.b + {p}c.c); }}"
        if k == 18:
            l = self.fresh("skip")
            return f"if ({self.expr(s)}) goto {l}; {self.block(s, depth + 1, 2)} {l}:;"
        if r.random() < .15:
            b = self.fresh("jb")
            return f"{{ jmp_buf {b}; if (setjmp({b}) == 0) {{ mix(3); back({b}); }} mix(4); }}"
        a = self.fresh("arr")
        return f"{{ u32 {a}[8]; for (int i = 0; i < 8; i++) {a}[i] = i * (u32){self.expr(s)}; mix({a}[{self.expr(s)} & 7]); }}"

    def wrap_asm(self, s):
        return "{ " + self.asm(s) + " }"

    def func(self, name, nparams, body):
        s = Scope()
        types = [self.one("u32", "u64", "s32", "s64", "u8", "s16") for _ in range(nparams)]
        s.vars = [f"a{i}" for i in range(nparams)]
        s.own = list(s.vars)
        lines = [self.decl(s) for _ in range(self.r.randrange(1, 8))] + [self.stmt(s, 0) for _ in range(body)]
        end = " ".join(f"mix({v});" for v in s.own)
        head = self.one("NOINLINE static", "NOINLINE static", "static", "INLINE")
        return f"{head} u64 {name}({', '.join(f'{t} a{i}' for i, t in enumerate(types)) or 'void'}) {{\n" + "\n".join(lines) + f"\n{end}\nreturn {self.expr(s)}; }}\n"

    def source(self):
        out = HEAD + "NOINLINE static void back(jmp_buf b) { longjmp(b, 1); }\n"
        for i in range(self.r.randrange(2, 6)):
            n = self.r.randrange(0, 8)
            out += self.func(f"f{i}", n, self.r.randrange(3, 10))
            self.funcs.append((f"f{i}", n))
        s = Scope()
        calls = "\n".join(f"mix({f}({', '.join(self.const() for _ in range(n))}));" for f, n in self.funcs for _ in range(2))
        return out + f'int main(void) {{ {calls}\nprintf("%llx\\n", sum); return 0; }}\n'


class Scope:
    def __init__(self, outer=None):
        self.vars = list(outer.vars) if outer else []  # can be read
        self.own = list(outer.own) if outer else []  # can be written, too


def sh(cmd, t=20, **env):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=t, cwd=d, env={**os.environ, "HSA_COREDUMP_PATTERN": "/dev/null", **env})
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return "timeout", "", ""


def reference(s):
    with open(f"{d}/{s}.c", "w") as f:
        f.write(Prog(s).source())
    # Not optimized: clang 23 mixes up registers when an asm goto has outputs and clobbers
    rc, _, err = sh(["clang", "-w", "-O0", "-fwrapv", "-fno-strict-aliasing", f"{s}.c", "-o", f"{s}.ref"])
    if rc:
        return None, err.strip().split("\n")[0]
    r = sh([f"./{s}.ref"], 5)
    os.remove(f"{d}/{s}.ref")
    return (r[0], r[1]), ""


def run(job):
    s, v = job
    o = f"{d}/{v}/{s}.o"
    if not os.path.exists(o) or os.path.getsize(o) == 0:
        return "no object"
    exe = f"{v}/{s}.exe"
    rc, _, err = sh(["clang", o, "-o", exe, "-lm"])
    if rc:
        return "link: " + err.strip().split("\n")[0][-150:]
    r = sh([f"./{exe}"], 10)
    os.remove(f"{d}/{exe}")
    return (r[0], r[1])


if __name__ == "__main__":
    t0 = time.time()
    seeds = list(range(first, first + count))
    variants = {"plain": {"HIP_CC_OPTIMIZE": "0"}, "optimized": {"HIP_CC_OPTIMIZE": "1"}}
    for v in variants:
        os.makedirs(f"{d}/{v}", exist_ok=True)
        for s in seeds:
            if os.path.exists(f"{d}/{v}/{s}.o"):
                os.remove(f"{d}/{v}/{s}.o")
    with ThreadPoolExecutor(os.cpu_count()) as ex:
        ref = dict(zip(seeds, ex.map(reference, seeds)))
        good = [s for s in seeds if ref[s][0] and ref[s][0][0] == 0]
        t1 = time.time()
        messages = {}
        for v, env in variants.items():
            rc, _, messages[v] = sh([compiler, "--outdir", v, *[f"{s}.c" for s in good]], 100, **env)
        t2 = time.time()
        jobs = [(s, v) for s in good for v in variants]
        got = dict(zip(jobs, ex.map(run, jobs)))
    bad = 0
    for s in good:
        res = {v: got[s, v] for v in variants}
        if all(r == ref[s][0] for r in res.values()):
            os.remove(f"{d}/{s}.c")
            continue
        bad += 1
        if bad <= 20:
            print(s, "clang:", ref[s][0][1].strip(), " ".join(f"{v}: {r if isinstance(r, str) else (r[1].strip() or 'exit ' + str(r[0]))}" for v, r in res.items()))
            for v in variants:
                if res[v] == "no object":
                    print("   ", next((l for l in messages[v].split("\n") if f"{s}." in l), messages[v].strip()[-200:]))
    skipped = [s for s in seeds if s not in good]
    print(f"{bad} bad of {len(good)} programs (generate and clang {t1 - t0:.0f} s, hip-cc {t2 - t1:.1f} s, run {time.time() - t2:.0f} s)" + (f"; {len(skipped)} without a reference, such as {skipped[0]}: {ref[skipped[0]][1] or ref[skipped[0]][0]}" if skipped else ""))
    sys.exit(bool(bad))
