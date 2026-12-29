#!/usr/bin/env bash
# Compiles each tests/smoke program and checks its exit code. Programs are
# compiled one at a time because they share one GPU; a hung kernel would
# otherwise take the other cases down with it.
cd "$(dirname "$0")/.." || exit 1
declare -A want=([ret]=42 [calls]=55 [macros]=100 [hello]=0 [sections]=46 [braced_strings]=0)
mkdir -p build/smoke; fail=0
for t in ret calls macros hello sections braced_strings; do
    rm -f "build/smoke/$t"
    timeout "${SMOKE_TIMEOUT:-12}" ./build/gpucc "tests/smoke/$t.c" -o "build/smoke/$t" > "build/smoke/$t.log" 2>&1; rc=$?
    if [ $rc -ne 0 ] || [ ! -x "build/smoke/$t" ]; then echo "FAIL $t: compiler rc=$rc"; tail -4 "build/smoke/$t.log"; fail=1; continue; fi
    timeout 5 "build/smoke/$t" > "build/smoke/$t.out" 2>&1; got=$?
    if [ $got -eq "${want[$t]}" ]; then echo "PASS $t"; else echo "FAIL $t: exit $got, want ${want[$t]}"; fail=1; fi
done
exit $fail
