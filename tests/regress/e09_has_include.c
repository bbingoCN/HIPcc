/* `#if __has_include(<stdio.h>)` is false.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
#if !__has_include(<stdio.h>)
T(1, 0);
#endif
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
