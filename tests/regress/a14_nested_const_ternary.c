/* `c ? 1 ? 2 : 3 : 4` skips past the outer colon when the inner condition is constant.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
T(1, (id(0) ? 1 ? 2 : 3 : 4) == 4); T(2, (id(1) ? 1 ? 2 : 3 : 4) == 2);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
