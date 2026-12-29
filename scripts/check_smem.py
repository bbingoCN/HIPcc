#!/usr/bin/env python3
"""Fail if a HIP executable contains misaligned scalar loads.

AMD's scalar loads (s_load_*) drop the low 2 bits of the base address and of
the offset separately. ROCm 10.2's compiler can split an aligned address into
an unaligned base plus an unaligned offset (18 + 2 for 20), which silently
reads 4 bytes too low. An offset that is not a multiple of 4 is always that bug.
"""
import collections, os, re, subprocess, sys, tempfile

llvm = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin/")
exe = os.path.abspath(sys.argv[1])
bad, loads, images = collections.Counter(), 0, 0
with tempfile.TemporaryDirectory() as d:
    # Extracts one image per linked source file, next to the (linked) executable.
    os.symlink(exe, d + "/exe")
    subprocess.run([llvm + "llvm-objdump", "--offloading", "exe"], cwd=d, check=True, stdout=subprocess.DEVNULL)
    for img in sorted(f for f in os.listdir(d) if "amdgcn" in f):
        images += 1
        p = subprocess.Popen([llvm + "llvm-objdump", "-d", "--no-show-raw-insn", "--mcpu=" + img.split("--")[-1], d + "/" + img],
                             stdout=subprocess.PIPE, text=True)
        fn = "?"
        for line in p.stdout:
            if line.endswith(">:\n"):
                fn = line.split("<", 1)[1][:-3]
            m = re.match(r"\s*s_load_dword\S* [^,]+, s\[\d+:\d+\], (?:s\d+ offset:)?(-?)(0x[0-9a-f]+|\d+)", line)
            if m:
                loads += 1
                if int(m[2], 0) % 4:
                    bad[fn] += 1
        if p.wait():
            sys.exit("llvm-objdump failed")
if not loads:
    sys.exit("no scalar loads found: the disassembly was not understood")
print(f"{exe}: {sum(bad.values())} misaligned of {loads} scalar loads in {images} GPU images")
for fn, n in bad.most_common():
    print(f"  {n:4d}  {fn[:110]}")
sys.exit(bool(bad))
