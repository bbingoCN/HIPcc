/* typeof(a + b), typeof(-c), typeof(1.5) take the type of the first operand, or int.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
int a = 1; long l = 2; unsigned char c = 200; unsigned u = 1; double d = 1.5;
T(1, sizeof(__typeof__(a + l)) == 8); T(2, sizeof(__typeof__(-c)) == 4); T(3, sizeof(__typeof__(a * d)) == 8); __typeof__(c + 0) k = 300; T(4, k == 300); __typeof__(1.5) f = 1.5; T(5, f == 1.5);
__typeof__(a - u) z = -1; T(6, z > 0); T(7, sizeof(__typeof__(!l)) == 4); T(8, sizeof(__typeof__(l == 1)) == 4);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
