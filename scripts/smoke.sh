#!/usr/bin/env bash
# Compiles each tests/smoke program and checks its exit code. Programs are
# compiled one at a time because they share one GPU; a hung kernel would
# otherwise take the other cases down with it.
cd "$(dirname "$0")/.." || exit 1
declare -A want=([ret]=42 [calls]=55 [macros]=100 [hello]=0 [sections]=46 [braced_strings]=0 [big_tables]=0 [nested_logic]=0 [main_noreturn]=0 [bitfield_init]=0 [int_literals]=0 [big_struct]=0)
mkdir -p build/smoke; fail=0
for t in ret calls macros hello sections braced_strings big_tables nested_logic main_noreturn bitfield_init int_literals big_struct; do
    rm -f "build/smoke/$t"
    timeout "${SMOKE_TIMEOUT:-12}" "${GPUCC:-./build/gpucc}" "tests/smoke/$t.c" -o "build/smoke/$t" > "build/smoke/$t.log" 2>&1; rc=$?
    if [ $rc -ne 0 ] || [ ! -x "build/smoke/$t" ]; then echo "FAIL $t: compiler rc=$rc"; tail -4 "build/smoke/$t.log"; fail=1; continue; fi
    timeout 5 "build/smoke/$t" > "build/smoke/$t.out" 2>&1; got=$?
    if [ $got -eq "${want[$t]}" ]; then echo "PASS $t"; else echo "FAIL $t: exit $got, want ${want[$t]}"; fail=1; fi
done

# Batch case: 20 files share a large header that only makes sense after a small one.
# Sharing its compiled form without the small one turned its struct members into globals.
d=build/smoke/batch; mkdir -p $d/out
printf '#ifndef TYPES_H\n#define TYPES_H\n#define MARK(x)\ntypedef struct node *node_ptr;\n#endif\n' > $d/types.h
{ printf '#ifndef BIG_H\n#define BIG_H\nstruct MARK(()) node { int member; node_ptr next; };\ntypedef node_ptr *node_list;\n'
  for i in $(seq 2000); do echo "extern int declared_$i(node_ptr first, node_list rest); /* padding */"; done; echo '#endif'; } > $d/big.h
main='int main(void){int s=0;'; protos=
for i in $(seq 20); do
    # value() is only static because of its first declaration; 20 global ones would clash.
    printf '/* file %d */\n#include "types.h"\n#include "big.h"\nstatic int value(void);\nint f%d(void){struct node n={value(),0};node_ptr p=&n;return p->member;}\nint value(void){return %d;}\n' $i $i $i > $d/f$i.c
    protos+="int f$i(void);"; main+="s+=f$i();"
done
# More macros, and more pieces of text between directives, than the initial tables hold.
{ for i in $(seq 17000); do echo "#define M_$i $i"; done; echo '#define ADD(x) +x'; echo 'int macros(void){return 0 ADD(M_1) ADD(M_17000);}'; } > $d/macros.c
{ echo 'int chunk(void){int n=0;'; for i in $(seq 10000); do printf '#if 1\nn++;\n#else\nn=0;\n#endif\n'; done; echo 'return n;}'; echo 'int after_chunks(void){return 7;}'; } > $d/chunks.c
echo "$protos int macros(void);int chunk(void);int after_chunks(void);$main return macros()==17001&&chunk()==10000&&after_chunks()==7?s:1;}" > $d/main.c
timeout "${SMOKE_TIMEOUT:-12}" "${GPUCC:-./build/gpucc}" --outdir $d/out $d/*.c > $d/log 2>&1; rc=$?
if [ $rc -ne 0 ]; then echo "FAIL batch: compiler rc=$rc"; tail -2 $d/log; fail=1
elif nm $d/out/*.o | grep -qE ' [BDC] (member|node_list|next)$'; then echo "FAIL batch: struct members became variables"; fail=1
elif ! cc $d/out/*.o -o $d/exe 2> $d/link; then echo "FAIL batch: $(grep -m1 -E 'multiple|undefined' $d/link)"; fail=1
else $d/exe; got=$?; [ $got -eq 210 ] && echo "PASS batch" || { echo "FAIL batch: exit $got, want 210"; fail=1; }; fi
exit $fail
