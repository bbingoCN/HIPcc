/* `alloca` moves the stack pointer while operands are still pushed, so they are popped from the wrong place.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int len(char *p) { return p != 0; }
void test(void) {
T(1, id(7) + len(__builtin_alloca(16)) == 8); int a[3] = { 1, 2, 3 }; T(2, a[id(1)] + (__builtin_alloca(16) != 0) == 3);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
