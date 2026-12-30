/* A postfix operator after `++` or `--` on a member, global or `*pp` is applied to the wrong address.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int ga[4] = { 10, 20, 30, 40 }, *gp = ga; struct s { int *q; char *c; } st;
void test(void) {
struct s *p = &st; p->q = ga; T(1, p->q++[0] == 10); T(2, p->q == ga + 1); T(3, gp++[0] == 10); T(4, gp == ga + 1); T(5, ga[0] == 10); int **pp = &gp; T(6, (*pp)++[0] == 20);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
