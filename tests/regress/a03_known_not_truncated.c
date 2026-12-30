/* A constant assigned to a narrower local is remembered without the conversion.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
unsigned char c; c = 300; if (c == 44) ; else T(1, 0);
signed char s; s = 200; if (s > 0) T(2, 0);
unsigned u; u = -1; if (u == 0xffffffff) ; else T(3, 0);
int i; i = 0xffffffff; if (i > 0) T(4, 0);
short h = 70000; if (h != 4464) T(5, 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
