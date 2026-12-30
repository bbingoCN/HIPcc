/* Vector types: layout, operators, subscripts, calls, shuffles. */
int printf(const char *, ...);
static int bad; static void T(int n, int ok) { if (!ok) { printf("check %d failed\n", n); bad = 1; } }
typedef float f4 __attribute__((vector_size(16))); typedef int i4 __attribute__((vector_size(16), __may_alias__)); typedef unsigned char b16 __attribute__((__vector_size__(16)));
typedef double d2 __attribute__((vector_size(16))); typedef short s4 __attribute__((vector_size(8))); typedef int i8 __attribute__((vector_size(32))); typedef unsigned u4 __attribute__((vector_size(16))); typedef long l2 __attribute__((vector_size(16)));
struct mat { f4 x, y, z, w; }; struct one { f4 v; }; struct c { char c; i4 v; }; static f4 gf = { 1, 2.5f, 3 }; static struct one go = { { 4, 5, 6, 7 } }; static i4 gi[2] = { { 1, 2, 3, 4 }, { 5 } };
static f4 scale(f4 a, float k) { return a * k; } static struct one so(int x, struct one a, double d, f4 b) { a.v += b; a.v[0] += x + d; return a; } static s4 half(s4 a) { return a >> 1; } static struct mat sm(struct mat m) { m.w = -m.x; return m; }
static f4 many(f4 a, f4 b, f4 c, f4 d, f4 e, f4 f, f4 g, f4 h, int i, f4 j, int k, f4 l) { return a + b + c + d + e + f + g + h + j * (float)i + l * (float)k; }
static float va(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); float s = 0; for (int i = 0; i < n; i++) { s += __builtin_va_arg(ap, int); f4 v = __builtin_va_arg(ap, f4); s = s * 2 + v[1]; } __builtin_va_end(ap); return s; }
int main(void) {
    T(1, sizeof(f4) == 16 && sizeof(struct mat) == 64 && sizeof(struct c) == 32 && _Alignof(f4) == 16 && sizeof(s4) == 8 && sizeof(i8) == 32);
    i4 a = { 1, 2, 3, 4 }, b = { 5, 6, 7, 8 }, c = a + b; T(2, c[2] == 10); c = a * b - 1; T(3, c[0] == 4 && c[3] == 31); c = b / a; T(4, c[0] == 5 && c[1] == 3 && c[3] == 2); c = b % 4; T(5, c[0] == 1 && c[3] == 0);
    c = a << 2; T(6, c[3] == 16); c = ~a; T(7, c[0] == -2); c = -a; T(8, c[1] == -2); c = a > 2; T(9, c[1] == 0 && c[2] == -1); c = a <= b; T(10, c[0] == -1); c = (a == 3) | (a != b); T(11, c[2] == -1); a[1] = 9; a[2] += 5; T(12, a[1] == 9 && a[2] == 8); c ^= c; T(13, !c[0] && !c[3]);
    f4 f = gf, g = scale(f, 2); T(14, g[0] == 2 && g[1] == 5 && g[3] == 0); f = g / f; T(15, f[0] == 2 && f[3] != f[3]); T(16, (g > 4)[1] == -1 && (g > 4)[0] == 0); f = -g; T(17, f[1] == -5); T(18, ((i4)gf)[0] == 0x3f800000); T(19, *((float *)&gf + 1) == 2.5f && ((f4){ 7, 8 })[1] == 8);
    struct one o = so(1, go, 0.5, gf); T(20, o.v[0] == 6.5f && o.v[1] == 7.5f && o.v[3] == 7); struct mat m = { gf, gf, gf, gf }; m = sm(m); T(21, m.w[1] == -2.5f && m.z[1] == 2.5f);
    s4 s = half((s4){ -4, 8, 1, 300 }); T(22, s[0] == -2 && s[1] == 4 && s[2] == 0 && s[3] == 150); T(23, (long)(s4){ 1, 0, 0, 2 } == 0x2000000000001);
    f4 w = { 1, 1, 1, 1 }; w = many(w, w, w, w, w, w, w, w, 3, w, 4, w); T(24, w[0] == 15 && w[3] == 15); T(25, va(3, 1, gf, 2, gf, 3, gf) == 4 * (2 + 2.5f) + 2 * (4 + 2.5f) + 6 + 2.5f);
    i8 e = { 1, 2, 3, 4, 5, 6, 7, 8 }; e = e * e + 1; T(26, e[7] == 65 && e[4] == 26); b16 h = { 250, 1 }; h += 10; T(27, h[0] == 4 && h[1] == 11 && h[15] == 10); u4 u = { -1u, 1 }; T(28, (u > 5)[0] == -1 && (u >> 31)[0] == 1); l2 l = { 1l << 40, -1 }; T(29, (l < 0)[1] == -1 && (l * 3)[0] == 3l << 40); d2 d = { 1, 2 }; d = d / 4 + d; T(30, d[1] == 2.5);
    c = __builtin_shuffle((i4){ 1, 2, 3, 4 }, (i4){ 3, 2, 1, 4 }); T(31, c[0] == 4 && c[2] == 2 && c[3] == 1); c = __builtin_shuffle((i4){ 1, 2, 3, 4 }, b, (i4){ 0, 4, 7, 9 }); T(32, c[1] == 5 && c[2] == 8 && c[3] == 2); c = __builtin_shufflevector(a, b, 0, 4, 1, 5); T(33, c[1] == 5 && c[2] == 9);
    f = __builtin_convertvector(b, f4); T(34, f[3] == 8); T(35, gi[0][3] == 4 && gi[1][0] == 5 && gi[1][3] == 0); f4 *p = &m.x; p++; T(36, (*p)[1] == 2.5f && p[1][2] == 3); int k = 2; T(37, b[k] == 7 && (a + b)[k] == 15);
    return bad;
}
