/* __COUNTER__ does not start at 0 in each file.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
#define C2(a, b) a##b
#define C(a, b) C2(a, b)
int C(x_, __COUNTER__) = 1; int C(x_, __COUNTER__) = 2; extern int x_0, x_1;
void test(void) {
T(1, x_0 == 1 && x_1 == 2);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
