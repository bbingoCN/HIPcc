/* A case label inside `if (0) { }` is dropped with the dead code.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int f(int x) { switch (x) { if (0) { case 1: return 11; } case 2: return 12; } return 13; }
void test(void) {
T(1, f(1) == 11); T(2, f(2) == 12);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
