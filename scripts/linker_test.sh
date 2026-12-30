#!/usr/bin/env bash
# Links small programs with the GPU linker and with gcc from the same objects, runs
# both, and compares output and exit code. gcc is only the reference here.
# Usage: linker_test.sh [hip-ld binary] [name pattern]
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; T="$ROOT/tests/linker"
SELF="$(realpath "$0")"; LD_GPU="$(realpath "${1:-$ROOT/build/hip-ld}")"; ONLY="${2:-.}"
W="$ROOT/build/linker/test"; mkdir -p "$W"; cd "$W" || exit 1
export LD_GPU LD_LIBRARY_PATH="$W" PATH

# ---- Objects, three compilers at a time ----
objects() {
    for s in main other; do
        echo "gcc -fcommon -O1 -c $T/$s.c -o $s.pie.o"
        echo "gcc -fcommon -O1 -fno-pie -c $T/$s.c -o $s.abs.o"
        echo "gcc -fcommon -O0 -g -fPIC -c $T/$s.c -o $s.pic.o"
        echo "gcc -fcommon -O2 -fPIC -mtls-dialect=gnu2 -c $T/$s.c -o $s.desc.o"
        echo "gcc -fcommon -O2 -fPIC -fno-plt -ffunction-sections -fdata-sections -c $T/$s.c -o $s.noplt.o"
        echo "gcc -fcommon -O1 -mcmodel=large -fno-pie -c $T/$s.c -o $s.large.o"
    done
    for s in grouped ar_a ar_b ar_unused; do echo "gcc -O1 -c $T/$s.c -o $s.o"; done
    echo "gcc -O1 -c $T/uselib.c -o uselib.pie.o"; echo "gcc -O1 -fno-pie -c $T/uselib.c -o uselib.abs.o"; echo "gcc -O1 -fPIC -c $T/uselib.c -o uselib.pic.o"
    echo "g++ -O1 -g -c $T/throw.cc -o throw.o"; echo "g++ -O1 -fno-pie -c $T/throw.cc -o throw.abs.o"; echo "gcc -c $T/ctors.s -o ctors.o"
    echo "gcc -O1 -shared -fPIC $T/lib.c -Wl,--version-script=$T/lib.map -Wl,-soname,libversioned.so -o libversioned.so"
}
stamp="$(cat "$T"/* "$SELF" | md5sum)"
if [ "$(cat stamp 2> /dev/null)" != "$stamp" ]; then
    objects | xargs -P3 -I{} sh -c '{}' || { echo "cannot build the test objects"; exit 1; }
    rm -f libtest.a libthin.a; ar rcs libtest.a ar_unused.o ar_a.o ar_b.o; ar rcsT libthin.a ar_unused.o ar_a.o ar_b.o
    echo "$stamp" > stamp
fi

# ---- Programs: name, then the arguments both linkers get ----
cases() {
    local v
    for v in pie pic desc noplt; do
        echo "main-$v main.$v.o other.$v.o grouped.o libtest.a -lm"
        echo "main-$v-fixed main.$v.o other.$v.o grouped.o libtest.a -lm -no-pie"
        echo "main-$v-static main.$v.o other.$v.o grouped.o libtest.a -lm -static"
        echo "main-$v-static-pie main.$v.o other.$v.o grouped.o libtest.a -lm -static-pie"
    done
    echo "main-abs main.abs.o other.abs.o grouped.o libtest.a -lm -no-pie"
    echo "main-abs-static main.abs.o other.abs.o grouped.o libtest.a -lm -static"
    echo "main-large main.large.o other.large.o grouped.o libtest.a -lm -no-pie"
    echo "main-rdynamic main.pie.o other.pie.o grouped.o -L. -ltest -lm -rdynamic"
    echo "main-thin main.pie.o other.pie.o grouped.o libthin.a -lm -Wl,-O1,--as-needed,--gc-sections"
    echo "main-archive-first libtest.a main.pie.o other.pie.o grouped.o -Wl,--start-group -lm -Wl,--end-group -s"
    echo "main-norelax main.pic.o other.noplt.o grouped.o libtest.a -lm -Wl,--no-relax"
    echo "lib-pie uselib.pie.o -L. -lversioned"; echo "lib-abs uselib.abs.o -L. -lversioned -no-pie"; echo "lib-pic uselib.pic.o libversioned.so -Wl,-rpath,$W"
    echo "throw throw.o -lstdc++"; echo "throw-static throw.o -lstdc++ -static"; echo "throw-abs throw.abs.o -lstdc++ -no-pie"
    echo "ctors ctors.o"; echo "ctors-static ctors.o -static"
}
one() { # one <name> <args...>
    local n=$1; shift
    # ld only finds archive members for files in front of the archive.
    local ref=("$@"); [ $n = main-archive-first ] && ref=("${@:2}" libtest.a -lm)
    if ! gcc "${ref[@]}" -o "$n.ref" > "$n.ref.log" 2>&1; then echo "SKIP $n: gcc cannot link it: $(grep -m1 -E 'error|undefined|ld:' "$n.ref.log" | cut -c1-160)"; return 1; fi
    rm -f "$n"
    if ! timeout 30 "$LD_GPU" "$@" -o "$n" > "$n.log" 2>&1; then echo "FAIL $n: $(head -3 "$n.log" | cut -c1-220)"; return 1; fi
    timeout 10 "./$n.ref" > "$n.ref.out" 2>&1; local want=$?; timeout 10 "./$n" > "$n.out" 2>&1; local got=$?
    # ld gives an IFUNC several addresses in a PIE, and copies only one of two names a
    # library has for a variable. Both break C's rules on addresses, so expect what C says.
    sed -i -e 's/^\(ifunc 3 2 3 same\) 0 0$/\1 1 1/' -e 's/^shared 123 100 library text same 0 1$/shared 123 123 library text same 1 1/' "$n.ref.out"
    local bad; bad=$(readelf -aW "$n" 2>&1 > /dev/null | head -1)
    if [ $got -ne $want ]; then echo "FAIL $n: exit $got, want $want"; return 1; fi
    if ! cmp -s "$n.out" "$n.ref.out"; then echo "FAIL $n: $(diff "$n.out" "$n.ref.out" | head -3 | tr '\n' '~')"; return 1; fi
    if [ -n "$bad" ]; then echo "FAIL $n: readelf: $bad"; return 1; fi
    echo "PASS $n"
}
export -f one
out=$(cases | grep -E "^[^ ]*$ONLY" | xargs -P3 -L1 bash -c 'one "$@"' _)
echo "$out" | sort

# ---- Errors have to be reported, and must not leave a program behind ----
refuse() { # refuse <text the message must contain> <args...>
    local want=$1 msg; shift; rm -f refused
    if msg=$(timeout 30 "$LD_GPU" "$@" -o refused 2>&1); then echo "FAIL accepted: $*"; return 1; fi
    if [ -e refused ]; then echo "FAIL left a file behind: $*"; return 1; fi
    if [[ $msg != *"$want"* ]]; then echo "FAIL wrong message for $*: $msg"; return 1; fi
    echo "PASS refuses: $want"
}
r=0
if [[ $ONLY == . ]]; then
    echo 'int f(void); int main(void) { return f(); }' > undef.c; echo 'int f(void) { return 1; }' > dup.c; echo 'extern int errno; int main(void) { return errno; }' > tls.c
    gcc -c undef.c dup.c tls.c; cp dup.o dup2.o; gcc -flto -c dup.c -o lto.o; head -c 900 main.pie.o > cut.o
    echo 'int gone(void); int half(void) { return gone(); }' > half.c; gcc -shared -fPIC half.c -o libhalf.so; echo 'int half(void); int main(void) { return half(); }' > usehalf.c; gcc -c usehalf.c
    # section 1 gets a name far outside the string table
    python3 -c 'import struct; d = bytearray(open("main.pie.o", "rb").read()); struct.pack_into("<I", d, struct.unpack_from("<Q", d, 40)[0] + 64, 0xfffffff0); open("badname.o", "wb").write(d)'
    echo junk > junk.o
    refuse 'undefined reference to `f'"'" undef.o || r=1
    refuse 'multiple definition of `f'"'" undef.o dup.o dup2.o || r=1
    refuse 'compile with -fPIE or link with -no-pie' main.abs.o other.abs.o grouped.o libtest.a -lm || r=1
    refuse 'thread-local' tls.o || r=1
    refuse '-flto' undef.o lto.o || r=1
    refuse 'damaged object file' cut.o || r=1
    refuse 'damaged object file' badname.o || r=1
    refuse 'libhalf.so: undefined reference to `gone'"'" usehalf.o -L. -lhalf || r=1
    refuse 'unknown file format' junk.o || r=1
    refuse 'cannot find -lnothere' undef.o dup.o -lnothere || r=1
    refuse '-shared is not supported' dup.o -shared || r=1
    refuse 'unknown linker option' undef.o dup.o -Wl,--no-such-option || r=1
fi
! grep -qE '^(FAIL|SKIP)' <<< "$out" && [ $r -eq 0 ]
