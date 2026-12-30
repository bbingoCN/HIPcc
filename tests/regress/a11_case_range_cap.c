/* `case lo ... hi:` covers only the first 257 values.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int f(int x) { switch (x) { case 0 ... 1000: return 1; case 0x1f300 ... 0x1f9ff: return 2; } return 0; }
void test(void) {
T(1, f(256) == 1); T(2, f(257) == 1); T(3, f(1000) == 1); T(4, f(1001) == 0); T(5, f(0x1f600) == 2);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
