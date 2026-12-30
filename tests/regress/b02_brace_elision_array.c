/* `int a[2][3] = {1,2,3,4,5}` stores nothing, and `int b[][2] = {1,2,3,4,5}` gets the wrong length.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int a[2][3] = { 1, 2, 3, 4, 5 }; int b[][2] = { 1, 2, 3, 4, 5 }; int m[2][3] = { { 1, 2, 3 }, 4, 5, 6 };
void test(void) {
int l[2][3] = { 1, 2, 3, 4, 5 }; static int s[2][3] = { 1, 2, 3, 4, 5 };
T(1, a[0][0] == 1 && a[1][1] == 5); T(2, sizeof b == 24 && b[2][0] == 5); T(3, m[1][0] == 4 && m[1][2] == 6); T(4, l[0][1] == 2 && l[1][1] == 5); T(5, s[1][1] == 5);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
