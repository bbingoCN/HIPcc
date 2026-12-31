#!/usr/bin/env python3
"""Random declarations outside of functions: hip-cc and clang must agree on the size, place and value of everything.

Structs whose members depend on the size of other structs, variables with all kinds of values and attributes, some of
them declared several times, names declared with typeof, and enums of any size. Each file is compiled twice, once the way large files are read.

usage: fuzz_decls.py [first seed] [count]
Failing programs are kept in build/fuzz_decls/<seed>.c. Set HIP_CC to test another binary.
"""
import os, random, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
compiler = os.path.abspath(os.environ.get("HIP_CC", root + "/build/hip-cc"))
linker = os.path.abspath(os.environ.get("HIP_LD", root + "/build/hip-ld"))
clang = next((c for c in ("/opt/rocm/llvm/bin/clang", "/usr/bin/clang") if os.path.exists(c)), "clang")
INTS = ["char", "signed char", "unsigned char", "short", "unsigned short", "int", "unsigned", "long", "unsigned long", "long long", "_Bool", "u8", "u32", "word"]


class Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.structs, self.types, self.out, self.checks, self.objects, self.funcs, self.arrays = [], [], [], [], [], [], []

    def num(self): return self.r.choice([str(self.r.randrange(-5, 300)), hex(self.r.randrange(1 << 31)), "(%d + 2 * %d)" % (self.r.randrange(50), self.r.randrange(9)), "E%d" % self.r.randrange(4), "sizeof(int)", "'x'", "(1 << %d)" % self.r.randrange(20), "~%d" % self.r.randrange(99)])

    def attributes(self, sections=True):
        r, a = self.r, []
        if r.random() < .25: a.append("__used__")
        if r.random() < .15: a.append("unused")
        if r.random() < .2: a.append("aligned(%d)" % r.choice([1, 2, 4, 8, 16, 32, 64]))
        if sections and r.random() < .2: a.append("section(%s)" % r.choice(['".data.one"', '".data." "two"', '"three"']))
        return "".join(r.choice([" __attribute__((%s))", " __attribute__((__unused__, %s))"]) % x for x in a)

    def size(self):  # an array size of 1 to 200 that depends on other types
        r = self.r
        if not self.types or r.random() < .45: return str(r.randrange(1, 9))
        t = r.choice(self.types)
        return r.choice(["sizeof(%s)", "sizeof(%s) / 2 + 1", "200 - sizeof(%s) %% 100", "(sizeof(%s) > 8 ? 3 : 5)", "sizeof(3 * sizeof(%s))", "1 + 64 / sizeof(%s)", "_Alignof(%s) * 2", "sizeof(%s *) - 5"]) % t

    def struct(self, n):
        r, members = self.r, []
        for i in range(r.randrange(1, 9) if r.random() < .9 else 30):
            k = r.random()
            if k < .45: members.append(("i", f"{r.choice(INTS)} m{i};", f"m{i}"))
            elif k < .53: members.append(("b", f"unsigned m{i} : {r.randrange(1, 32)};", f"m{i}"))
            elif k < .7: members.append(("a", f"{r.choice(INTS)} m{i}[{self.size()}];", f"m{i}"))
            elif k < .78: members.append(("p", f"const char *m{i};", f"m{i}"))
            elif k < .84: members.append(("f", f"enum e (*m{i})(enum e, struct later *);", f"m{i}"))
            elif k < .9: members.append(("u", f"union {{ int m{i}; long m{i}x; }};", f"m{i}"))
            elif self.structs and k < .93:
                a, b = (r.choice(self.structs[-4:])[0] for _ in "ab")
                members.append(("s", r.choice(["struct {{ {a} x; char y; }} m{i}{d};", "union {{ char c; {a} x; {b} y; }} m{i}{d};", "struct {{ char c; struct {{ {a} x; union {{ {b} y; int z; }}; }} in; }} m{i}{d};"]).format(a=a, b=b, i=i, d=r.choice(["", "", "[3]"])), f"m{i}"))
            elif self.arrays and k < .96: members.append(("s", f"{r.choice(self.arrays)} m{i}{r.choice(['', '', '[2]'])};", f"m{i}"))
            elif self.structs: members.append(("s", f"{r.choice(self.structs)[0]} m{i}{r.choice(['', '', '[3]', '[2][2]'])};", f"m{i}"))
        if not members: members = [("i", "int m0;", "m0")]
        body = " ".join(m[1] for m in members)
        packed = r.choice(["", "", "", " __attribute__((packed))", " __attribute__((aligned(16)))"])
        if r.random() < .3: name = f"t{n}"; self.out.append(f"typedef struct {{ {body} }}{packed} {name};")
        else:
            name = f"struct s{n}"
            if r.random() < .3: self.out.append(f"struct s{n};")
            self.out.append(f"struct s{n} {{ {body} }}{packed};")
            if r.random() < .3: self.out.append(f"typedef struct s{n} a{n};"); self.types.append(f"a{n}")
        self.structs.append((name, members)); self.types.append(name)
        if r.random() < .3: self.array(n)
        if r.random() < .15: self.out.append(f"static __typeof__({name}) o{n};"); self.checks.append(f'printf("o{n} %lu\\n", (long)sizeof o{n});')
        self.checks.append(f'printf("{name} %lu %lu\\n", (long)sizeof({name}), (long)_Alignof({name}));')

    def array(self, n):  # a type that is an array of a struct or of such arrays
        r = self.r
        of = r.choice(self.arrays + [x[0] for x in self.structs[-3:]])
        self.out.append(f"typedef {of} l{n}[{r.randrange(1, 4)}]{r.choice(['', '', '[2]'])};")
        self.arrays.append(f"l{n}"); self.types.append(f"l{n}")
        self.checks.append(f'printf("l{n} %lu %lu\\n", (long)sizeof(l{n}), (long)_Alignof(l{n}));')

    def value(self, members, depth=0):
        r, parts = self.r, []
        named = r.random() < .7
        chosen = members if not named else r.sample(members, r.randrange(0, len(members) + 1))
        for kind, _, m in chosen:
            v = {"i": self.num, "b": lambda: str(r.randrange(2)), "u": self.num, "a": lambda: "{ %s }" % self.num(), "p": lambda: r.choice(['"text"', '"a" "b\\x41"', "0", "chars + 1"]), "f": lambda: r.choice(["0", "pick", "&pick"]), "s": lambda: "{ 0 }"}[kind]()
            if not named and kind == "u": v = "{ %s }" % v
            parts.append((r.choice([".%s = ", ".%s = ", "%s: "]) % m if named else "") + v)
        return "{ %s }" % ", ".join(parts or ["0"])

    def variable(self, n):
        r, name, static = self.r, f"v{n}", self.r.choice(["static ", "", "static "])
        const, at = r.choice(["", "", "const "]), self.attributes()
        before, after = (at, "") if r.random() < .5 else ("", at)
        if const and "section" in at: const = ""
        k, extra = r.random(), ""
        if k < .35:
            t = r.choice(INTS); decl, val = f"{static}{const}{t}{before} {name}{after}", self.num()
        elif k < .5:
            s = "".join('"%s" ' % "".join(r.choice(["a", "bc", "\\n", "\\0", "\\101", "\\x41\" \"", "\\\\", "é"]) for _ in range(r.randrange(9))) for _ in range(r.randrange(1, 40 if r.random() < .1 else 4)))
            decl, val = f"{static}{const}{r.choice(['char', 'unsigned char'])}{before} {name}[]{after}", s
        elif k < .6:
            decl, val = f"{static}const char{before} *{const}{name}{after}", r.choice(['"pointer"', "chars", "&chars[2]", "0"])
        elif k < .68:
            decl, val = f"{static}enum e{before} {name}{after}", r.choice(["E1", "2"])
        elif self.structs:
            t, members = r.choice(self.structs); decl, val = f"{static}{const}{t}{before} {name}{after}", self.value(members)
            if r.random() < .15: val = f"({t}){val}"
        else: return
        lines = [f"{decl} = {val};"]
        if "[]" not in decl and r.random() < .25: lines.insert(r.randrange(2), decl + ";")
        elif "[]" not in decl and r.random() < .15: lines = [decl + ";"]
        if not static and r.random() < .3: lines.insert(r.randrange(len(lines) + 1), f"extern {decl.replace(at, '')};" if "[]" in decl else f"extern {decl};")
        if not static and r.random() < .2 and lines[0].startswith("extern") is False: lines.append(f"extern typeof({name}) {name};")
        self.out += lines
        align = [int(x.split(")")[0]) for x in at.split("aligned(")[1:]]
        pointers = [name] if k >= .5 and k < .6 else [f"{name}.{m}" for kind, _, m in (members if k >= .68 else []) if kind in "pf"]
        self.checks.append(f'copy(&{name}, sizeof {name});' + "".join(f" pointer((void *){p}, (char *)&{p} - (char *)&{name});" for p in pointers) + f' dump("{name}", &{name}, sizeof {name}, {max(align + [1])});')

    def constant(self, names, depth=2):
        r, k = self.r, self.r.random()
        if depth == 0 or k < .3: return r.choice([str(r.randrange(300)), hex(r.randrange(1 << 31)), f"{r.randrange(1 << 31)}u", f"{r.randrange(99)}ull", "'c'", "sizeof(long)", "E2", r.choice(names or ["E3"])])
        a, b = self.constant(names, depth - 1), self.constant(names, depth - 1)
        if k < .6: return f"({r.choice(INTS[:-3] + ['unsigned long long', 'long int', 'unsigned short int'])})({a})"
        if k < .7: return f"({r.choice('-~!+')}{a})"
        if k < .76: return f"(({a}) {r.choice(['/', '%'])} {r.randrange(1, 40)})"
        if k < .84: return f"((unsigned long long)({a}) << {r.randrange(40)})"
        if k < .9: return f"(({a}) {r.choice(['<', '>', '==', '!=', '<=', '>=', '&&', '||'])} ({b}) ? {self.constant(names, 0)} : {r.randrange(99)})"
        return f"(({a}) {r.choice('|&^')} ({b}))"

    def enum(self, i):
        r, names, items = self.r, [], []
        own, uses = r.choice([.1, .6, .95]), r.choice([0, .02, .5])
        for n in range(r.choice([3, 20, 64, 65, 130, 300])):
            name = f"K{i}_{n}"
            items.append(name + (f" = {self.constant(names[-40:] if r.random() < uses else [])}" if r.random() < own else ""))
            names.append(name)
        self.out.append(f"enum {'__attribute__((packed)) ' if r.random() < .2 else ''}k{i} {{ {', '.join(items)} }};")
        self.checks.append(f'printf("k{i} %lu\\n", sizeof(enum k{i}));')
        self.checks += [f'printf("{n} %llx\\n", (unsigned long long){n});' for n in names]

    def text(self):
        r = self.r
        self.out = ["typedef unsigned char u8; typedef unsigned int u32; typedef unsigned long word;", "int printf(const char *, ...);",
                    "enum e { E0, E1, E2 = 40, E3 };", "struct later;", "static const char chars[] = \"characters\";", "static enum e pick(enum e a, struct later *b) { return b ? a : E1; }",
                    "typedef int function(int);", "extern typeof(function) twice;", "extern typeof(twice) twice;"]
        for n in range(r.randrange(5, 45)): (self.struct if r.random() < .4 else self.variable)(n)
        if r.random() < .4: self.enum(0)
        self.out += ["int twice(int x) { return 2 * x; }", "struct later { int x; };",
                     "static unsigned char bytes[100000];", "static void copy(const void *p, unsigned long n) { for (unsigned long i = 0; i < n; i++) bytes[i] = ((const unsigned char *)p)[i]; }",
                     "static void pointer(const void *p, unsigned long at) { // their values differ, so what they point to is shown",
                     '    printf(p == (void *)pick ? "pick " : p ? "\'%s\' " : "0 ", (const char *)p);', "    for (int i = 0; i < 8; i++) bytes[at + i] = 0;", "}",
                     "static void dump(const char *name, const void *p, unsigned long n, unsigned long align) {", '    printf("%s %lu %d:", name, n, (int)((unsigned long)p % align));',
                     '    for (unsigned long i = 0; i < n; i++) printf(" %x", bytes[i]);', '    printf("\\n");', "}",
                     "int main(void) {", '    printf("%d\\n", twice(4));'] + ["    " + c for c in self.checks] + ["    return 0;", "}"]
        return "\n".join(self.out) + "\n"


def sh(cmd, env=None, t=60):
    try: p = subprocess.run(cmd, capture_output=True, timeout=t, env=dict(os.environ, HSA_COREDUMP_PATTERN="/dev/null", **(env or {})))
    except subprocess.TimeoutExpired: return -1, b"timeout"
    return p.returncode, p.stdout + p.stderr


def main():
    first, count = int(sys.argv[1]) if len(sys.argv) > 1 else 1, int(sys.argv[2]) if len(sys.argv) > 2 else 200
    keep = root + "/build/fuzz_decls"; os.makedirs(keep, exist_ok=True)
    bad = same = refused = 0
    for lo in range(first, first + count, 100):
        d = tempfile.mkdtemp(prefix="fuzz_decls."); seeds = range(lo, min(lo + 100, first + count))
        for s in seeds: open(f"{d}/{s}.c", "w").write(Gen(s).text())
        with ThreadPoolExecutor(6) as ex: ref = list(ex.map(lambda s: sh([clang, "-w", "-O0", "-fuse-ld=lld", f"{d}/{s}.c", "-o", f"{d}/{s}.ref"]), seeds))
        good = [s for s, x in zip(seeds, ref) if x[0] == 0]
        refused += len(seeds) - len(good)
        for how, env in (("small", {"HIP_CC_LARGE_FILE": "99999999"}), ("large", {"HIP_CC_LARGE_FILE": "1"})):
            os.makedirs(f"{d}/{how}", exist_ok=True)
            log = sh([compiler, "-w", "--outdir", f"{d}/{how}"] + [f"{d}/{s}.c" for s in good], env, 120)[1].decode(errors="replace")

            def check(s):
                if not os.path.exists(f"{d}/{how}/{s}.o"): return s, "does not compile: " + next((l for l in log.split("\n") if f"/{s}." in l), log[-200:])
                r = sh([linker, f"{d}/{how}/{s}.o", "-o", f"{d}/{how}/{s}"])
                if r[0]: return s, "does not link: " + r[1].decode(errors="replace")[:200]
                a, b = sh([f"{d}/{s}.ref"], t=10), sh([f"{d}/{how}/{s}"], t=10)
                if a == b: return s, ""
                la, lb = a[1].decode(errors="replace").split("\n"), b[1].decode(errors="replace").split("\n")
                k = next((i for i in range(min(len(la), len(lb))) if la[i] != lb[i]), min(len(la), len(lb)))
                return s, f"clang: {la[k:k + 1]} | hip-cc: {lb[k:k + 1]}"[:400]
            with ThreadPoolExecutor(6) as ex: res = list(ex.map(check, good))
            for s, why in res:
                if not why: same += 1; continue
                bad += 1
                shutil.copy(f"{d}/{s}.c", f"{keep}/{s}.c")
                if bad <= 12: print(f"seed {s}, read as a {how} file: {why}", flush=True)
    print(f"{bad} bad, {same} the same as clang's, {refused} refused by clang")
    return bad != 0


sys.exit(main())
