// Some expressions are compiled once to find out their type or value and then again where they belong. The jumps and labels
// of the first time must be forgotten: other code is in their place.
static inline __attribute__((always_inline)) int feature(int bit) {
    asm goto("btl %0, %1\n jc %l[yes]" : : "r"(bit), "r"(5) : "cc" : yes);
    return 0;
yes:
    return 1;
}
static inline __attribute__((always_inline)) int test_bit(int n, const unsigned long *p) { return 1UL & (p[n >> 6] >> (n & 63)); }
unsigned long words[8] = {5};
static inline __attribute__((always_inline)) unsigned long read_it(void) { unsigned long v; asm volatile("movq $42, %0" : "=r"(v)); return v; }
__attribute__((noinline)) int other(int x) { return x * 2; }
#define HAS(bit) (__builtin_constant_p(bit) && ((bit) >> 5 == 12) ? 0 : (__builtin_constant_p(test_bit(bit, words)) ? test_bit(bit, words) : feature(bit)))
__attribute__((noinline)) unsigned long pick(int r) { unsigned long a; a = HAS(12 * 32 + 17) ? other(r) : read_it(); return a; }
__attribute__((noinline)) unsigned long pick2(int r) { unsigned long a; a = HAS(2) ? other(r) : read_it(); return a + other(1); }
#define BLOCK(x) ({ int r = (x); if (r > 3) goto big; r += 10; goto out; big: r += 100; out: r; })
__attribute__((noinline)) int block1(int x) { return _Generic(1 ? BLOCK(x) : 1, int: other(x) + 1, default: 0); }
int main(void) {
    if (pick(3) != 42) return 1;
    if (pick2(3) != 8) return 2;
    if (block1(1) != 3) return 3;
    return 0;
}
