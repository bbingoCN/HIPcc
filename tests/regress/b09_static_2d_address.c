/* `*m + 5` and `*(m + 1) + 1` as address constants.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int m[3][4]; int *a = *m + 5, *b = *(m + 1) + 1;
void test(void) {
T(1, a == &m[1][1]); T(2, b == &m[1][1]);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
