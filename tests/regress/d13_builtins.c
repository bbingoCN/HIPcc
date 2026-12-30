/* Builtins that end up as calls to functions that do not exist (link errors).
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
double m = id(-2); T(1, __builtin_fabs(m) == 2); T(2, __builtin_copysign(1.0, m) == -1); T(3, !__builtin_isnan(m)); T(4, __builtin_parity(id(7)) == 1); T(5, __builtin_abs(id(-5)) == 5); T(6, __builtin_strcmp("a", "b") < 0); T(7, __builtin_signbit(m) != 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
