/* vector_size types.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
typedef int v4 __attribute__((vector_size(16)));
void test(void) {
v4 a = { 1, 2, 3, 4 }, b = { 5, 6, 7, 8 }; v4 c = a + b; T(1, sizeof a == 16); T(2, c[2] == 10);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
