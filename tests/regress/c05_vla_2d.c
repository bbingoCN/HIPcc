/* A local `int b[n][m]` crashes or overlaps.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
int n = id(4); int b[n][n + 1]; b[2][3] = 7; b[3][2] = 8; T(1, b[2][3] == 7); T(2, (char *)(b + 1) - (char *)b == 20); T(3, sizeof b == 80);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
