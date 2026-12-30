/* -x is computed as 0 - x, and the literal -0.0 loses its sign.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
double g = -0.0;
void test(void) {
double z = id(0); T(1, __builtin_memcmp(&(double){ -z }, &g, 8) == 0); T(2, 1 / -z < 0); T(3, 1 / -0.0 < 0); float f = z; T(4, 1 / -f < 0); T(5, 1 / g < 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
