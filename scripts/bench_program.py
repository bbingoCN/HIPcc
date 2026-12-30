#!/usr/bin/env python3
"""Compile time of a program that has its own build system, without linking: gcc -O2 on all threads
against the warm HIPcc daemon. Takes the program's own compile commands, from its build directory:

  make V=1 | bench_program.py <build dir>                      (a clean build)
  ninja -t commands <program> | bench_program.py <build dir>   (Meson, CMake)

A test build of the same files can be left out with grep (curl: `grep -v UNITTESTS`).
Files that are compiled twice, for a static and a shared library, count once. HIPcc gets all files that
share their options in one call. Prints the fastest of 5 runs (gcc: 2).
"""
import os, re, shlex, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIENT = ROOT + "/build/hip-cc-client"


def unit(cwd, args):
    """(directory, options, source) of a compile command, or None if it doesn't compile a C file."""
    flags, src, i = [], None, 0
    while i < len(args):
        a = args[i]
        if a in ("-I", "-D", "-U", "-isystem", "-include", "-iquote"):
            flags += [a, args[i + 1]]
        elif re.match(r"-(I|D|U|std=|f(un)?signed-char)", a):
            flags.append(a)
        elif a.endswith(".c") and not a.startswith("-") and args[i - 1] not in ("-o", "-MT", "-MF", "-MQ"):
            src = a
        i += 2 if a in ("-I", "-D", "-U", "-isystem", "-include", "-iquote", "-o", "-MT", "-MF", "-MQ") else 1
    return (cwd, tuple(flags), src) if src and "-c" in args else None


def read(tree, text):
    groups, dirs, seen = {}, [tree], set()
    for line in text.replace("\\\n", " ").split("\n"):
        m = re.match(r"make(?:\[\d+\])?: (Entering|Leaving) directory '(.*)'", line)
        if m:
            dirs = dirs + [m[2]] if m[1] == "Entering" else dirs[:-1] or [tree]
            continue
        m = re.search(r"(?:^|[;&:]\s*)((?:gcc|cc|clang)\s.*)", line)
        if not m or " -c " not in m[1] or line.startswith("libtool: link"):
            continue
        cmd = re.sub(r"`test -f '([^']*)' \|\| echo '([^']*)'`", lambda k: "" if os.path.exists(f"{dirs[-1]}/{k[1]}") else k[2], m[1])
        u = unit(dirs[-1], shlex.split(cmd.split("&&")[0].split(">")[0]))
        if not u:
            continue
        key = (os.path.realpath(u[0] + "/" + u[2]), frozenset(f for f in u[1] if f != "-DPIC"))
        if key not in seen:
            seen.add(key)
            groups.setdefault(u[:2], []).append(u[2])
    return groups


def fastest(runs, compile_all):
    best = None
    for _ in range(runs):
        t = time.time()
        if any(r.returncode for r in compile_all()):
            sys.exit("a file doesn't compile")
        best = min(best or 1e9, time.time() - t)
    return round(best * 1000)


groups = read(os.path.abspath(sys.argv[1]), sys.stdin.read())
if not groups:
    sys.exit("no compile commands found")
quiet = dict(stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(os.cpu_count()) as ex:
    jobs = [(cwd, ["cc", "-O2", "-w", *flags, "-c", f, "-o", f"{d}/{n}_{k}.o"])
            for n, ((cwd, flags), files) in enumerate(groups.items()) for k, f in enumerate(files)]
    gcc = lambda: list(ex.map(lambda j: subprocess.run(j[1], cwd=j[0], **quiet), jobs))
    # files of the same name can't share an output directory
    calls = []
    for (cwd, flags), files in groups.items():
        parts = []
        for f in files:
            p = next((p for p in parts if os.path.basename(f) not in map(os.path.basename, p)), None)
            p.append(f) if p else parts.append([f])
        calls += [(cwd, [CLIENT, "--outdir", f"{d}/h{len(calls) + k}", "--batch-size", "128", *flags, *p]) for k, p in enumerate(parts)]
    hip = lambda: [subprocess.run(c, cwd=cwd, **quiet) for cwd, c in calls]
    subprocess.run([CLIENT, "--daemon-stop"], **quiet)
    hip()
    h, g = fastest(5, hip), fastest(2, gcc)
    subprocess.run([CLIENT, "--daemon-stop"], **quiet)
print(f"{len(jobs)} files in {len(calls)} calls: gcc -O2 {g} ms, HIPcc {h} ms, {g / h:.1f} times")
