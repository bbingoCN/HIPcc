/* A char array member filled with single characters or strings without braces.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct s { char a[4]; int n; }; struct s k = { 'a', 'b', 'c', 'd', 9 }; struct s h[] = { "ab", 5, "cd", 6 };
void test(void) {
struct s l = { 'a', 'b', 'c', 'd', 9 }; T(1, k.a[3] == 'd' && k.n == 9); T(2, sizeof h == 16 && h[1].a[0] == 'c' && h[1].n == 6); T(3, l.a[1] == 'b' && l.n == 9);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
