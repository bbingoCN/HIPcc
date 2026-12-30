/* A call through a dereferenced pointer or a table is not seen as a side effect and vanishes from `(*fp)() && 0`.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int n; int f(void) { return ++n; } int (*tab[1])(void) = { f }; struct s { int (*fn)(void); } ops = { f };
void test(void) {
int (*fp)(void) = f; struct s *p = &ops; if ((*fp)() && 0) T(1, 0); T(2, n == 1); if (tab[0]() && 0) T(3, 0); T(4, n == 2); if ((p->fn)() || 1) ; T(5, n == 3);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
