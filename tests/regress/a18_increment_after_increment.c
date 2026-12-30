/* `p++->x++` ignores the second `++`; `p++->f(1)` drops the call.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct s { int x; int (*f)(int); };
void test(void) {
struct s a[3] = { { 1, id }, { 2, id }, { 3, id } }, *p = a; T(1, p++->x++ == 1); T(2, a[0].x == 2); T(3, p == a + 1); T(4, p++->f(9) == 9); T(5, p == a + 2);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
