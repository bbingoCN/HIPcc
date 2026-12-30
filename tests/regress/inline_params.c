// Inlined functions with asm: a parameter that changes through a pointer is no constant, and names whose
// address the caller takes have nothing to do with the callee's.
static inline __attribute__((always_inline)) int through_pointer(int x) { __asm__("nop"); int *p = &x; *p = 5; return x; }
static int other = 9, target = 7;
static inline __attribute__((always_inline)) int sym_through_pointer(int *q) { __asm__("nop"); int **p = &q; *p = &other; return *q; }
static inline __attribute__((always_inline)) long imm(int *const key, const int branch) {
    long r;
    __asm__(".pushsection .keys,\"aw\"\n.quad %c1 + %c2\n.popsection\nleaq %c1+%c2(%%rip), %0" : "=r"(r) : "i"(key), "i"(branch));
    return r;
}
static void take(void *a, ...) { __asm__("" : : "r"(a)); }
#define N(x) int v##x = x; take(&v##x);
#define N10(x) N(x##0) N(x##1) N(x##2) N(x##3) N(x##4) N(x##5) N(x##6) N(x##7) N(x##8) N(x##9)
static long many(void) {
    N10(1) N10(2) N10(3) N10(4) N10(5) N10(6) N10(7) N10(8) N10(9) N10(11) N10(12) N10(13) N10(14) N10(15) N10(16) N10(17) N10(18) N10(19)
    N10(21) N10(22) N10(23) N10(24) N10(25) N10(26) N10(27) N10(28) N10(29) N10(31) N10(32) N10(33) N10(34) N10(35) N10(36) N10(37) N10(38) N10(39)
    return imm(&target, 4);
}
int main(void) {
    if (through_pointer(3) != 5) return 1;
    if (sym_through_pointer(&target) != 9) return 2;
    if (many() != (long)&target + 4) return 3;
    return 0;
}
