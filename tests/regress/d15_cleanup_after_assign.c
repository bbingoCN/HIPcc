/* Assigning a constant to a variable with a cleanup function switches the cleanup off.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int seen; void cl(int *p) { seen = seen * 10 + *p; } int f(void) { __attribute__((cleanup(cl))) int a = 1; a = 3; return 5; } int x, nulls; void fr(int **p) { nulls += !*p; } void g(void) { __attribute__((cleanup(fr))) int *p = &x; p = 0; }
void test(void) {
T(1, f() == 5); T(2, seen == 3); g(); T(3, nulls == 1);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
