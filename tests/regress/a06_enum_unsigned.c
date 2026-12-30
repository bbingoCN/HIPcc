/* The type of an enum without negative values is unsigned int in gcc; here it is int.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
enum e { A, B };
void test(void) {
enum e x = A; T(1, x - 1 > 0); T(2, !(x > -1)); enum e y = -1; T(3, (long)y == 4294967295L); T(4, y / 2 == 2147483647);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
