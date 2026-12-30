/* __VA_OPT__ (gcc 8, clang 6).
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int f(int a, ...) { return a; }
#define F(x, ...) f(x __VA_OPT__(,) __VA_ARGS__)
void test(void) {
T(1, F(1) == 1); T(2, F(1, 2) == 1);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
