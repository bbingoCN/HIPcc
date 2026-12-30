/* `[lo ... hi] = v` stops after 256 elements in a local array and after 4096 elsewhere.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int g[10000] = { [0 ... 9999] = 5 }; const char *names[6000] = { [0 ... 5999] = "x" };
void test(void) {
int l[1000] = { [0 ... 999] = 5 }; static short s[10000] = { [0 ... 9999] = 3 };
T(1, l[256] == 5); T(2, l[999] == 5); T(3, g[4096] == 5); T(4, g[9999] == 5); T(5, names[5999] != 0); T(6, s[9999] == 3);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
