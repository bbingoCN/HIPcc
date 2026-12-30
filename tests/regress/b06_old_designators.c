/* GNU `field: value` and `[i] value` are not understood.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct s { int a, b; }; struct s g = { b: 4, a: 3 }; int t[4] = { [1] 5, [3] 6 };
void test(void) {
struct s l = { b: 4, a: 3 }; T(1, g.a == 3 && g.b == 4); T(2, t[1] == 5 && t[3] == 6); T(3, l.a == 3 && l.b == 4);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
