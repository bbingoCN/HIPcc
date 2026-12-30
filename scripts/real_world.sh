#!/usr/bin/env bash
# Compiles five real C projects with hip-cc, runs the results, and compares their
# output with the same sources built by gcc -O2. Nothing of gcc is in hip-cc's programs:
# hip-cc compiles the test drivers too, and hip-ld links.
# Usage: real_world.sh [hip-cc binary] [project...]
export HSA_COREDUMP_PATTERN=/dev/null # a crash dump of the GPU is gigabytes
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; B="$ROOT/benchmarks"; cd "$ROOT" || exit 1
CC_GPU="$(realpath "${1:-build/hip-cc}")"; shift
OUT="$ROOT/build/real_$(basename "$(dirname "$CC_GPU")")"; REF="$ROOT/build/real_ref"; mkdir -p "$OUT" "$REF"
names=("$@"); [ $# -eq 0 ] && names=(zlib lua zstd mbedtls sqlite)

setup() {
    drv=(); libs=(-lm)
    case $1 in
    zlib)    files=($(ls $B/zlib-1.3.1/*.c)); flags=(-I$B/zlib-1.3.1 -DHAVE_UNISTD_H -D_LARGEFILE64_SOURCE=1); drv=($B/zlib-1.3.1/test/minigzip.c) ;;
    lua)     files=($(ls $B/lua-5.4.7/src/*.c | grep -v luac.c)); flags=(-I$B/lua-5.4.7/src -DLUA_USE_POSIX) ;;
    zstd)    files=($(find $B/zstd-1.5.6/lib -name '*.c' -not -path '*/legacy/*' | sort)); flags=(-I$B/zstd-1.5.6/lib -I$B/zstd-1.5.6/lib/common -DZSTD_DISABLE_ASM -DXXH_NAMESPACE=ZSTD_); drv=($ROOT/tests/real/zstd_roundtrip.c); libs+=(-lpthread) ;;
    mbedtls) files=($(ls $B/mbedtls-2.28.9/library/*.c)); flags=(-I$B/mbedtls-2.28.9/include -I$B/mbedtls-2.28.9/library -D_POSIX_C_SOURCE=200112L); drv=($B/mbedtls-2.28.9/programs/test/selftest.c) ;;
    sqlite)  files=($B/sqlite-amalgamation-3470200/{sqlite3,shell}.c); flags=(-I$B/sqlite-amalgamation-3470200 -D_GNU_SOURCE -DSQLITE_THREADSAFE=1 -DSQLITE_OMIT_LOAD_EXTENSION); libs+=(-lpthread) ;;
    esac
}
run() { # run <name> <exe>: prints output that must match between compilers
    case $1 in
    zlib)    "$2" < "$B/sqlite-amalgamation-3470200/shell.c" | tee >(md5sum) | "$2" -d | md5sum ;;
    lua)     "$2" "$ROOT/tests/real/check.lua" ;;
    zstd)    "$2" "$B/sqlite-amalgamation-3470200/shell.c" ;;
    # "note:" lines name the AES code path, which depends on compiler macros.
    mbedtls) "$2" 2>&1 | grep -v ' note: ' ;;
    sqlite)  "$2" :memory: < "$ROOT/tests/real/check.sql" ;;
    esac
}
link() { cc -O1 -w "${flags[@]}" "${drv[@]}" "$1"/*.o -o "$2" "${libs[@]}"; }
LD_GPU="$(dirname "$CC_GPU")/hip-ld"; [ -x "$LD_GPU" ] || LD_GPU="$ROOT/build/hip-ld"
gpu_link() { local d; for d in "${drv[@]}"; do "$CC_GPU" "${flags[@]}" -c "$d" -o "$1/driver_$(basename "$d" .c).o" || return; done; "$LD_GPU" "$1"/*.o -o "$2" "${libs[@]}"; }

# Reference builds use every core; they finish before any GPU timing starts.
for n in "${names[@]}"; do setup $n
    [ -x "$REF/$n.exe" ] || { mkdir -p "$REF/$n"; (cd "$REF/$n" && printf '%s\n' "${files[@]}" | xargs -P"$(nproc)" -n1 cc -O2 -w "${flags[@]}" -c)
    link "$REF/$n" "$REF/$n.exe"; }
    run $n "$REF/$n.exe" > "$REF/$n.out" 2>&1
done
fail=0
for n in "${names[@]}"; do setup $n
    o=$(mktemp -d "$OUT/$n.XXXX"); t0=$(date +%s%N)
    timeout 40 "$CC_GPU" --outdir "$o" --batch-size 128 "${flags[@]}" "${files[@]}" > "$OUT/$n.log" 2>&1; rc=$?
    ms=$(( ($(date +%s%N) - t0) / 1000000 )); got=$(find "$o" -name '*.o' -size +0 | wc -l)
    line="$n: ${#files[@]} files in ${ms} ms"
    if [ $rc -ne 0 ] || [ "$got" -ne ${#files[@]} ]; then echo "FAIL $line: compiler rc=$rc, $got objects: $(tail -1 "$OUT/$n.log" | cut -c1-200)"; fail=1; continue; fi
    if ! gpu_link "$o" "$o/exe" > "$OUT/$n.link" 2>&1; then echo "FAIL $line: link: $(grep -m1 -iE 'error|undefined|multiple' "$OUT/$n.link" | cut -c1-200)"; fail=1; continue; fi
    export -f run; export B ROOT; timeout 40 bash -c "run $n $o/exe" > "$OUT/$n.out" 2>&1
    if cmp -s "$OUT/$n.out" "$REF/$n.out"; then echo "PASS $line, output identical to gcc"; else echo "FAIL $line: output differs: $(diff "$OUT/$n.out" "$REF/$n.out" | sed -n 2p | cut -c1-160)"; fail=1; fi
done
exit $fail
