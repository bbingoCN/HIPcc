/* After `p = &x`, a later `x = 0` makes the compiler treat x as 0 although *p can change it.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct ctx { int *err; };
void run(struct ctx *c) { *c->err = 7; }
int *gp; void set(void) { *gp = 9; }
void test(void) {
int e; struct ctx c = { &e }; e = 0; run(&c); if (e) T(1, 1); else T(1, 0);
int x, *p = &x; x = 3; *p = 5; if (x == 3) T(2, 0); T(3, x == 3 ? 0 : 1);
int y; gp = &y; y = 0; set(); while (y == 0) { T(4, 0); break; }
int z; void *v = &z; z = 1; __builtin_memset(v, 0, 4); if (z) T(5, 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
