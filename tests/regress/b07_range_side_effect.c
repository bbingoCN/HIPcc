/* The value of a range designator is evaluated once per element.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
int e = 0; int r[3] = { [0 ... 2] = ++e }; T(1, e == 1); T(2, r[2] == 1);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
