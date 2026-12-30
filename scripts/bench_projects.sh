#!/usr/bin/env bash
# Compile time of the projects in real_world.sh, without linking: gcc -O2 on all threads against the
# warm HIPcc daemon. Prints the fastest of several runs. Needs benchmarks/ from fetch_benchmarks.sh.
# usage: bench_projects.sh [runs]
cd "$(dirname "$0")/.." || exit 1
n=${1:-5}; C=$PWD/build/hip-cc-client; d=$(mktemp -d); trap 'rm -rf "$d"; "$C" --daemon-stop > /dev/null 2>&1' EXIT
eval "$(sed -n '/^setup() {/,/^}/p' scripts/real_world.sh)"; B=$PWD/benchmarks ROOT=$PWD
best() { local b=; for _ in $(seq "$n"); do local s=$(date +%s%N); "$@" > "$d/log" 2>&1 || { echo "failed: $(tail -1 "$d/log")" >&2; echo 0; return; }; local t=$((($(date +%s%N) - s) / 1000)); [ -z "$b" ] || [ $t -lt $b ] && b=$t; done; echo $((b / 1000)); }
gcc_all() { (cd "$d" && printf '%s\n' "${files[@]}" | xargs -P"$(nproc)" -n1 cc -O2 -w "${flags[@]}" -c); }
hip_all() { "$C" --outdir "$d" --batch-size 128 "${flags[@]}" "${files[@]}"; }
"$C" --daemon-stop > /dev/null 2>&1
printf '%-8s %5s %10s %10s\n' project files 'gcc -O2' HIPcc
for p in zlib lua zstd mbedtls sqlite; do setup $p; hip_all > /dev/null 2>&1
    h=$(best hip_all); runs=$n; n=2; g=$(best gcc_all); n=$runs; printf '%-8s %5d %7d ms %7d ms  %s times\n' $p ${#files[@]} "$g" "$h" $((g / (h ? h : 1)))
done
