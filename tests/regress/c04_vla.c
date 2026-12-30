/* sizeof a variable-length array is 8, and arrays with two variable dimensions or variable array parameters use a wrong stride.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int sum(int n, int a[n][n]) { return a[1][0] * 10 + a[n - 1][n - 1]; }
void test(void) {
int n = id(4); int a[n]; T(1, sizeof a == 16); char v[n * 100]; __builtin_memset(v, 1, sizeof v); T(2, v[399] == 1); int c[3][3] = { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } }; T(3, sum(3, c) == 49);
const int k = 5; int e[k]; T(4, sizeof e / sizeof e[0] == 5); a[3] = 1; T(5, a[3] == 1);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
