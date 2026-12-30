/* An inner struct or array without its own braces takes one value and the rest of the list is lost or shifted.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct aa { int a; long c[2]; int d; }; struct aa g = { 1, 2, 3, 4 }; struct aa t[] = { 1, 2, 3, 4, 5, 6, 7, 8 };
struct in { int a, b; }; struct o { struct in i; int c; struct in j[2]; int d; }; struct o go = { 1, 2, 3, 4, 5, 6, 7, 8 };
struct op { const char *n; int v; }; struct op ops[] = { "x", 1, "y", 2 };
void test(void) {
struct aa l = { 1, 2, 3, 4 }; static struct aa s = { 1, 2, 3, 4 };
T(1, l.c[0] == 2 && l.c[1] == 3 && l.d == 4); T(2, g.c[1] == 3 && g.d == 4); T(3, s.d == 4); T(4, sizeof t == 2 * sizeof *t && t[1].a == 5 && t[1].d == 8);
T(5, go.i.b == 2 && go.c == 3 && go.j[1].b == 7 && go.d == 8); T(6, sizeof ops == 2 * sizeof *ops && ops[1].v == 2);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
