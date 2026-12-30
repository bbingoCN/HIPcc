// Inline asm with SSE and x87 operands, clobbers, matching constraints and register variables.
typedef unsigned long ulong;

static double sqrt_sd(double x) { double r; __asm__("sqrtsd %1, %0" : "=x"(r) : "x"(x)); return r; }
static float add_ss(float a, float b) { __asm__("addss %1, %0" : "+x"(a) : "x"(b)); return a; }
static double add_mem(double a, const double *p) { __asm__("addsd %1, %0" : "+x"(a) : "m"(*p)); return a; }
static double either(double a, double b) { __asm__("mulsd %1, %0" : "+x"(a) : "xm"(b)); return a; }
static int truncate(double x) { int r; __asm__("cvttsd2si %1, %0" : "=r"(r) : "x"(x)); return r; }
static long truncate_mem(const double *p) { long r; __asm__("cvttsd2si %1, %0" : "=r"(r) : "m"(*p)); return r; }
static ulong bits(double x) { ulong r; __asm__("movq %1, %0" : "=r"(r) : "x"(x)); return r; }
static double matched(double x) { double r; __asm__("addsd %0, %0" : "=x"(r) : "0"(x)); return r; }
static long double root(long double x) { __asm__("fsqrt" : "+t"(x)); return x; }
static long double power2(long double x, long double n) { long double r; __asm__("fscale" : "=t"(r) : "0"(x), "u"(n)); return r; }
static double as_double(double x) { double r; __asm__("fabs" : "=t"(r) : "0"(x)); return r; }
static float in_general(float x) { unsigned u; __asm__("movl %1, %0" : "=r"(u) : "r"(x)); u ^= 0x80000000u; return *(float *)&u; }
static double named(double a, double b) {
    register double x __asm__("xmm9") = a, y __asm__("xmm3") = b;
    __asm__("subsd %%xmm3, %%xmm9" : "+x"(x) : "x"(y));
    return x;
}
static double clobbers(double a, double b) {
    double r;
    __asm__("xorps %%xmm0, %%xmm0\n\txorps %%xmm1, %%xmm1\n\tmovapd %1, %0\n\tsubsd %2, %0" : "=&x"(r) : "x"(a), "x"(b) : "xmm0", "xmm1");
    return r;
}
static int bytes(const char *a, const char *b) {
    int m;
    __asm__("movdqu %1, %%xmm4\n\tmovdqu %2, %%xmm5\n\tpcmpeqb %%xmm5, %%xmm4\n\tpmovmskb %%xmm4, %0" : "=r"(m) : "m"(*(const char (*)[16])a), "m"(*(const char (*)[16])b) : "xmm4", "xmm5");
    return m;
}
// The first of the characters of `set` in the 16 bytes at s, as gcc's own lexer looks for it (SSE4.2)
static int first_of(const char *s, const char *set, int n) {
    int i;
    __asm__("movdqu %3, %%xmm6\n\t%vpcmpestri $0, (%1), %%xmm6" : "=c"(i) : "r"(s), "a"(n), "m"(*(const char (*)[16])set), "d"(16) : "xmm6", "cc");
    return i;
}
static int has_sse42(void) { unsigned a = 1, b, c = 0, d; __asm__("cpuid" : "+a"(a), "=b"(b), "+c"(c), "=d"(d)); return c >> 20 & 1; }
static unsigned short control(void) { unsigned short w = 0; __asm__("fnstcw %0" : "=m"(w)); return w; }

static int count;
static int counted(int x) { count += x; return count; }
// An empty template still evaluates its operands and hands the inputs over to the outputs in the same register.
static int empty(void) {
    int x = 1, y = 7, i = 0, a[3] = { 1, 2, 3 }, *p = a;
    __asm__ volatile("" : : "r"(counted(5)));            if (count != 5) return 1;
    __asm__ volatile("" : : "r"(i++), "m"(a[i++]));      if (i != 2) return 2;
    __asm__("" : "=a"(x) : "a"(y));                      if (x != 7) return 3;
    __asm__("" : "+r"(*p++));                            if (p != a + 1 || a[0] != 1) return 4;
    __asm__("" : "=r"(x) : "0"(y + 1), "r"(counted(1))); if (x != 8 || count != 6) return 5;
    __asm__("" : "=S"(x), "=D"(y) : "D"(3), "S"(4));     if (x != 4 || y != 3) return 6;
    return 0;
}

int main(void) {
    double d = 2.75;
    if (sqrt_sd(6.25) != 2.5) return 1;
    if (add_ss(1.5f, 2.25f) != 3.75f) return 2;
    if (add_mem(1.0, &d) != 3.75) return 3;
    if (either(3.0, d) != 8.25) return 4;
    if (truncate(-7.9) != -7) return 5;
    if (truncate_mem(&d) != 2) return 6;
    if (bits(1.0) != 0x3FF0000000000000ul) return 7;
    if (matched(2.5) != 5.0) return 8;
    if (root(12.25L) != 3.5L) return 9;
    if (power2(1.5L, 4.0L) != 24.0L) return 10;
    if (as_double(-3.5) != 3.5) return 11;
    if (in_general(1.5f) != -1.5f) return 12;
    if (named(5.5, 2.0) != 3.5) return 13;
    if (clobbers(9.0, 4.0) != 5.0) return 14;
    if (bytes("0123456789abcdef", "0123x56789abcdeX") != 0x7FEF) return 15;
    if ((control() & 0x3F) != 0x3F) return 16;
    if (has_sse42() && first_of("a long line of te\n", "gz\n            ", 3) != 5) return 17;
    if (empty()) return 20 + empty();
    return 0;
}
