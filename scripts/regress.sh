#!/usr/bin/env bash
# Runs the two collections of small programs that HIPcc once compiled wrongly.
#   tests/regress  checks itself: main returns 0, the number of the failed check, or 98 if it never got to the end.
#                  Runs four times: without optimization, with -O1, with -O2, and with little memory for macros, tiny tasks and new memory full of garbage
#   tests/compare  has to print the same as when gcc compiles it
# usage: regress.sh [name pattern]   (HIP_CC and HIP_LD pick the tools)
cd "$(dirname "$0")/.." || exit 1
export HSA_COREDUMP_PATTERN=/dev/null # a crash dump of the GPU is gigabytes
G="${HIP_CC:-./build/hip-cc}" L="${HIP_LD:-./build/hip-ld}" d=build/regress; mkdir -p $d/a $d/o1 $d/o2 $d/garbage $d/alone.d $d/b $d/ref; find $d -type f -delete
# Known gaps, and what is wrong. They have to stay errors, not turn into wrong code.
errors=' d08_complex d10_nested_function used_too_early '
# A `const` on the pointed-to type is not part of a type yet.
gaps=' types_compatible '
# Only links once the unused code is gone.
optimized_only=' dead_code '
fail=0 pass=0
ok() { pass=$((pass + 1)); }; bad() { echo "FAIL $*"; fail=1; }
a=($(ls tests/regress/*"${1:-}"*.c 2>/dev/null)); b=($(ls tests/compare/*"${1:-}"*.c 2>/dev/null))
[ ${#a[@]} -gt 0 ] && timeout 60 "$G" --outdir $d/a "${a[@]}" > $d/a.log 2>&1
for o in 1 2; do [ ${#a[@]} -gt 0 ] && timeout 60 "$G" -O$o --outdir $d/o$o "${a[@]}" > $d/o$o.log 2>&1; done
[ ${#a[@]} -gt 0 ] && HIP_CC_MACRO_MEMORY=32768 HIP_CC_TASK_TOKENS=6 HIP_CC_POISON=1 timeout 60 "$G" --outdir $d/garbage "${a[@]}" > $d/garbage.log 2>&1
for f in "${a[@]}"; do [[ $f == *many_symbols.c ]] && { HIP_CC_POISON=1 timeout 60 "$G" -c "$f" -o $d/alone.o > $d/alone.log 2>&1 && ok || bad "$f, alone: $(grep -m1 -i error $d/alone.log)"; }; done
# In two batches, the two buffers for the results, and nothing else, have to be registered with the GPU (read from HIP's log).
[ ${#a[@]} -gt 1 ] && { n=$(AMD_LOG_LEVEL=3 timeout 60 "$G" --batch-size $(((${#a[@]} + 1) / 2)) --outdir $d/alone.d "${a[@]}" 2>&1 | grep -ac 'hipHostRegister ('); [ $n -le 2 ] && ok || bad "two batches: $n buffers registered instead of 2"; }
[ ${#b[@]} -gt 0 ] && timeout 60 "$G" --outdir $d/b "${b[@]}" > $d/b.log 2>&1
for f in "${b[@]}"; do n=$(basename "$f" .c); echo "$f $n"; done | xargs -P"$(nproc)" -L1 bash -c 'cc -w -O0 $0 -o build/regress/ref/$1 -lm 2> /dev/null'
for v in a o1 o2 garbage; do for f in "${a[@]}"; do n=$(basename "$f" .c); as=$n; [ $v = a ] || as="$n, $v"
    [[ $v = a || $v = garbage ]] && [[ $optimized_only == *" $n "* ]] && continue
    if [[ $errors == *" $n "* ]]; then [ -e $d/$v/$n.o ] && bad "$as: compiles, but is expected to be an error" || ok; continue; fi
    [ -e $d/$v/$n.o ] || { bad "$as: $(grep -m1 "$n" $d/$v.log)"; continue; }
    "$L" $d/$v/$n.o -o $d/$v/$n -lm 2> $d/link || { bad "$as: $(tail -1 $d/link)"; continue; }
    out=$(timeout 5 $d/$v/$n 2>&1); rc=$?; [ $rc -eq 0 ] && ok || bad "$as: exit $rc, checks: $out"
done; done
for f in "${b[@]}"; do n=$(basename "$f" .c); [[ $gaps == *" $n "* ]] && continue
    [ -e $d/ref/$n ] || { echo "skip $n: gcc does not build it"; continue; }
    [ -e $d/b/$n.o ] || { bad "$n: $(grep -m1 "$n" $d/b.log)"; continue; }
    "$L" $d/b/$n.o -o $d/b/$n -lm -lpthread 2> $d/link || { bad "$n: $(tail -1 $d/link)"; continue; }
    timeout 5 $d/ref/$n > $d/ref.out 2>&1; r=$?; timeout 5 $d/b/$n > $d/out 2>&1; rc=$?
    [ $r = $rc ] && cmp -s $d/ref.out $d/out && ok || bad "$n: exit $rc, gcc's $r; $(diff -a $d/ref.out $d/out | sed -n 2,3p | tr '\n' ' ')"
done
echo "$pass passed"; exit $fail
