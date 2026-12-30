/* A value after `.x[1].a = 4` or `.n.q = 6` must continue inside that subobject; it is dropped or goes elsewhere.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct i { int a, b; }; struct s { struct i x[3]; int t; }; struct s g = { .x[1].a = 4, 5 }; struct s h = { .x[2] = { 3 }, 9 };
struct u { int a; struct { int x, y; }; int e; }; struct u k = { .y = 4, 5 };
void test(void) {
struct s l = { .x[1].a = 4, 5 }; T(1, g.x[1].b == 5); T(2, h.t == 9); T(3, k.e == 5 && k.a == 0); T(4, l.x[1].b == 5); struct u m = { .y = 4, 5 }; T(5, m.e == 5 && m.a == 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
