/* Constant conditions of if/while/for are computed in 64 bits instead of the C type.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
if (~0u != 0xffffffff) T(1, 0);
if (~0xffffffffu) T(2, 0);
if (~0U >> 31 != 1) T(3, 0);
if (0xffffffffu + 1) T(4, 0);
if (-1 != 0xffffffffu) T(5, 0);
if (0x80000000u << 1) T(6, 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
