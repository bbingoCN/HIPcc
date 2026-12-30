/* Case values are not converted to the type of the switch expression.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int u(unsigned x) { switch (x) { case -1: return 1; } return 0; }
int s(int x) { switch (x) { case 0xffffffff: return 1; case 0x80000000: return 2; } return 0; }
void test(void) {
T(1, u(-1)); T(2, s(-1) == 1); T(3, s(-2147483647 - 1) == 2);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
