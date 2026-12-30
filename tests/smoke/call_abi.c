/* The System V calling convention: structs in va_arg, packed structs, long double, __int128, many arguments. */
#include <stdarg.h>
int printf(const char *, ...); int snprintf(char *, unsigned long, const char *, ...); int strcmp(const char *, const char *);
static int bad; static void T(int n, int ok) { if (!ok) { printf("check %d failed\n", n); bad = 1; } }
struct ii { int x, y; }; struct di { double a; int b; }; struct ff { float a, b, c; }; struct l3 { long a, b, c; }; struct c5 { char c[5]; };
struct ld { long double v; }; union li { long double v; int i; };
struct __attribute__((packed)) pk { char c; long l; };
static int va(int n, ...) {
    va_list ap; va_start(ap, n);
    struct ii p = va_arg(ap, struct ii); struct di q = va_arg(ap, struct di); struct ff f = va_arg(ap, struct ff); long double l = va_arg(ap, long double);
    struct l3 t = va_arg(ap, struct l3); __int128 w = va_arg(ap, __int128); struct c5 c = va_arg(ap, struct c5); struct ld m = va_arg(ap, struct ld);
    int e = 0; for (int i = 0; i < 9; i++) e = e * 3 + va_arg(ap, int);
    double d = 0; for (int i = 0; i < 9; i++) d = d * 2 + va_arg(ap, double);
    __int128 w2 = va_arg(ap, __int128); int last = va_arg(ap, int); va_end(ap);
    T(1, p.x == 1 && p.y == 2); T(2, q.a == 3 && q.b == 4); T(3, f.a == 5 && f.b == 6 && f.c == 7); T(4, l == 8.25L); T(5, t.a == 9 && t.b == 10 && t.c == 11);
    T(6, (long)(w >> 64) == -1 && (long)w == -12); T(7, c.c[0] == 'a' && c.c[4] == 'e'); T(8, m.v == -1.5L); T(9, e == 9841); T(10, d == 511); T(11, w2 == 13); T(12, last == 14);
    return n;
}
static long double ldarg(int a, long double b, struct ld c, long double d, char e) { return a * 1000 + b * 100 + c.v * 10 + d + e; }
static struct ld ldret(long double a) { struct ld r = { a * 2 }; return r; }
static union li liret(int a) { union li r; r.i = a; return r; }
static __int128 i128(int a, int b, int c, int d, int e, __int128 f, int g, __int128 h) { return f * h + a + b + c + d + e + g; }
static struct pk pkf(struct pk a, long k) { a.l += k; return a; }
static struct c5 c5f(struct c5 a) { a.c[0]++; return a; }
static struct ff fff(struct ff a) { a.c++; return a; }
static int empty(struct {} a, int b) { return b; }
long callee_pk(struct pk p, long k) __asm__("callee_pk_impl");
__asm__(".text\ncallee_pk_impl: movq 9(%rsp), %rax\n addq %rdi, %rax\n ret\n");
// A zero-width bit-field leaves the class of its eightbyte alone, other unnamed ones make it an integer.
struct zero_width { float f; int : 0; };
struct unnamed_bits { float f; int : 3; };
static struct zero_width add_one(struct zero_width x) { x.f += 1; return x; }
static struct unnamed_bits add_two(struct unnamed_bits x) { x.f += 2; return x; }
static int unnamed_fields(void) {
    float (*volatile in_xmm)(float) = (float (*)(float))add_one;
    long (*volatile in_gpr)(long) = (long (*)(long))add_two;
    union { float f; int i; } in = { 2.5f }, out;
    out.i = (int)in_gpr(in.i);
    return in_xmm(1.5f) != 2.5f || out.f != 4.5f;
}

int main(void) {
    struct ii p = { 1, 2 }; struct di q = { 3, 4 }; struct ff f = { 5, 6, 7 }; struct l3 t = { 9, 10, 11 }; struct c5 c = { "abcde" }; struct ld m = { -1.5L };
    T(20, va(1, p, q, f, 8.25L, t, (__int128)-12, c, m, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1., 1., 1., 1., 1., 1., 1., 1., 1., (__int128)13, 14) == 1);
    T(21, ldarg(1, 2.5L, m, 0.25L, 1) == 1236.25L); T(22, ldret(1.25L).v == 2.5L); T(23, liret(77).i == 77);
    T(24, i128(1, 2, 3, 4, 5, (__int128)1 << 70, 6, 3) == ((__int128)3 << 70) + 21);
    struct pk k = { 'x', 40 }; k = pkf(k, 2); T(25, k.c == 'x' && k.l == 42); T(26, callee_pk(k, 5) == 47);
    c = c5f(c); T(27, c.c[0] == 'b' && c.c[4] == 'e'); f = fff(f); T(28, f.a == 5 && f.c == 8);
    char s[80]; snprintf(s, sizeof s, "%.3Lf %d %Lg %s", 1.0L / 3, 5, -2.5e4000L, "z"); T(29, !strcmp(s, "0.333 5 -2.5e+4000 z"));
    long double (*fp)(int, long double, struct ld, long double, char) = ldarg; T(30, fp(0, 1, m, 0, 0) == 85);
    T(31, !unnamed_fields());
    return bad;
}
