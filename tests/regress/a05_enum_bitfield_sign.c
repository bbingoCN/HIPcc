/* Enums without negative values are signed, so a bit-field that uses its top bit reads back negative (gcc: unsigned).
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
enum cls { NOT, FRONTEND, MD, NORMAL }; enum tls { T0, T1, T2, T3, T4 }; enum mode { M0, M200 = 200 };
struct d { enum cls c : 2; enum tls t : 3; enum mode m : 8; }; struct d g = { NORMAL, T4, M200 };
static const char tab[] = { 1, 2, 3, 4 };
void test(void) {
struct d l = { NORMAL, T4, M200 }; struct d *p = &l;
T(1, p->c == NORMAL); T(2, p->t == T4); T(3, p->m == M200); T(4, g.c == NORMAL); T(5, g.m == M200);
if (p->c == NORMAL) T(6, tab[p->c] == 4); switch (p->t) { case T4: break; default: T(7, 0); }
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
