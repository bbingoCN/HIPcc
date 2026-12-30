/* Address constants from parenthesized or offset strings in a table end the table early.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
const char *a[] = { "xyz" + 1, &"xyz"[2], "z" }; char e[] = ("abc"); const char *s = &"hello"[2];
void test(void) {
T(1, a[2] && a[2][0] == 'z'); T(2, a[1] && a[1][0] == 'z'); T(3, sizeof e == 4 && e[2] == 'c'); T(4, s && s[0] == 'l');
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
