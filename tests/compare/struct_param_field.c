/* An int field in the upper half of a struct passed in a register, read more than once: it gets a register that nothing loads. */
int printf(const char *, ...);
typedef struct { int x, y, w, h; } C; typedef struct { double a[19]; } Big; typedef struct { int a, b; } S2; typedef struct { long a, b; } L2; typedef struct { double a, b; } D2;
static Big b1(const int *a, const int *b, C c, double x) { Big r = { }; r.a[0] = c.h + c.h; printf("%d %d ", c.x, c.h); return r; }
static int b2(const int *a, const int *b, C c, double x) { int q = c.h; printf("%d %d %d ", c.x, c.h, q + c.h); return 0; }
static int b3(C c) { int q = c.h; printf("%d %d %d ", c.y, c.h, q + c.h); return 0; }
static int b4(C c, double x, double y) { int q = c.y; printf("%d %d %d ", c.y, c.h, q + c.y); return 0; }
static int b5(S2 c, double x) { int q = c.b; printf("%d %d %d ", c.b, c.b, q + c.b); return 0; }
static int b6(L2 c, double x) { long q = c.b; printf("%ld %ld %ld ", c.b, c.b, q + c.b); return 0; }
static int b7(D2 c, double x) { double q = c.b; printf("%g %g %g ", c.b, c.b, q + c.b); return 0; }
int main(void) { C c = { 1, 2, 3, 4 }; int z = 0; b1(&z, &z, c, 5); b2(&z, &z, c, 5); b3(c); b4(c, 1, 2); S2 s = { 1, 2 }; L2 l = { 3, 4 }; D2 d = { 5, 6 }; b5(s, 1); b6(l, 1); b7(d, 1); return 0; }
