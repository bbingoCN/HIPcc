#!/usr/bin/env bash
# Runs many compilers at once, as `make -j` does, and counts failures. usage: stress_parallel.sh [jobs] [runs]
cd "$(dirname "$0")/.." || exit 1
j=${1:-12} n=${2:-120}; export G="${HIP_CC:-./build/hip-cc}" d=$(mktemp -d) HSA_COREDUMP_PATTERN=/dev/null
trap 'rm -rf "$d"' EXIT
one() { f=$(ls benchmarks/lua-5.4.7/src/l[a-z]*.c | sed -n "$((($1 % 30) + 1))p"); timeout 60 "$G" -Ibenchmarks/lua-5.4.7/src -c "$f" -o "$d/$1.o" > "$d/$1.log" 2>&1; echo $?; }; export -f one
s=$(date +%s%N); r=$(seq "$n" | xargs -P "$j" -I{} bash -c 'one {}' | sort | uniq -c)
echo "$j at once, $n runs, $((($(date +%s%N) - s) / 1000000)) ms; exit codes (count, code):" $r
[ "$(wc -l <<< "$r")" -eq 1 ] && [[ $r == *" 0" ]]
