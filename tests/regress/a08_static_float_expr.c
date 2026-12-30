/* A float constant expression in a file-scope or static initializer keeps only its first literal.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
double a = 1.0 / 2, b = 1e3 + 5, c = (1.5 + 2) * 2, d = 180.0 / 3.0, e = 2 * 3.5; float f = 1.0f / 4;
struct { double d; float f; } s[] = { { 1.0 / 4, 2.0f / 4 } }; double t[] = { 0.5, 1 + 0.5, -(1.5), 7 }; int i = 2.5 * 2; _Bool q = 0.5;
void test(void) {
static double l = 3.0 / 4;
T(1, a == 0.5); T(2, b == 1005); T(3, c == 7); T(4, d == 60); T(5, e == 7); T(6, f == 0.25f); T(7, s[0].d == 0.25); T(8, s[0].f == 0.5f);
T(9, t[1] == 1.5); T(10, t[2] == -1.5); T(11, t[3] == 7); T(12, i == 5); T(13, q); T(14, l == 0.75);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
