/* goto out of a scope does not run the cleanups of that scope.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int seen; void cl(int *p) { seen = seen * 10 + *p; } int f(int k) { __attribute__((cleanup(cl))) int a = id(1); if (k) { __attribute__((cleanup(cl))) int b = id(2); if (k == 1) goto out; return 9; } out: return a; }
void test(void) {
T(1, f(1) == 1); T(2, seen == 21); seen = 0; T(3, f(2) == 9); T(4, seen == 21); seen = 0; T(5, f(0) == 1); T(6, seen == 1);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
