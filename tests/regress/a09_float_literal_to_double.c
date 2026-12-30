/* `double x = 1.1f` at file scope keeps the double value of 1.1.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
double a = 1.1f; double b[] = { 0.1f };
void test(void) {
static double c = 1.1f; float f = 1.1f, h = 0.1f; T(1, a == f); T(2, b[0] == h); T(3, c == f);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
