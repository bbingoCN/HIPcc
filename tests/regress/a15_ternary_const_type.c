/* With a constant condition ?: has the type of the chosen arm instead of the common type.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
T(1, (1 ? -1 : 0u) > 0); T(2, (1 ? 1 : 2.0) / 2 == 0.5); T(3, sizeof(1 ? 1 : 1L) == 8); int i = -1; T(4, (long long)(1 ? i : 0u) == 4294967295LL); char c = 1; T(5, sizeof(id(1) ? c : c) == 4);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
