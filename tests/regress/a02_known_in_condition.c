/* An assignment inside && || ?: is taken to have happened, although it may be skipped.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
int x; x = 2; id(0) && (x = 1); if (x == 1) T(1, 0);
int y; y = 2; id(1) || (y = 1); if (y == 1) T(2, 0);
int z; z = 2; id(0) ? (z = 1) : 0; if (z == 1) T(3, 0);
int w; w = 2; int r = id(0) && (w = 1); if (w == 1) T(4, 0); T(5, r == 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
