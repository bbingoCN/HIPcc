/* The same with a leading struct or union member in a local: the program crashes.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct in { int a, b; }; struct o { struct in i; int c; }; union u { int i; long l; }; struct w { union u u; int b; };
void test(void) {
struct o x = { 1, 2, 3 }; T(1, x.i.b == 2 && x.c == 3); struct w w = { 1, 2 }; T(2, w.u.i == 1 && w.b == 2);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
