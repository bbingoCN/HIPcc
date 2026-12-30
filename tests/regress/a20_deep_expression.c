/* Expressions nested past the parser's depth limit of 128 are cut off without an error: 9 casts or 15 calls with parentheses are enough.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int f(int x) { return x + 1; }
void test(void) {
int a = id(1); T(1, (int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)((int)(1 + (long)(a)))))))))))))))))))))))) == 13);
T(2, f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (f((1 + (a)))))))))))))))))))))))))))))))))))))))))))))))))))))))))))) == 41);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
