/* A pointer initialized with an array compound literal at file scope.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int *p = (int[]){ 4, 5 }; struct s { int *q; int n; } s = { (int[]){ 1, 2, 3 }, 3 };
void test(void) {
T(1, p && p[1] == 5); T(2, s.n == 3); T(3, s.q && s.q[2] == 3);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
