/* sizeof(!x), sizeof(-c), sizeof(a == b) and sizeof(1 ? a : b) inside constant expressions use an operand's type.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
long l; char c; char a1[sizeof(!l)], a2[sizeof(-c)], a3[sizeof(l == 1)]; enum { E = sizeof(l && l), F = sizeof(1 ? c : 1L) };
void test(void) {
T(1, sizeof a1 == 4); T(2, sizeof a2 == 4); T(3, sizeof a3 == 4); T(4, E == 4); T(5, F == 8); static int s = sizeof(-c); T(6, s == 4);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
