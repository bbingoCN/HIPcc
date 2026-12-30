/* Struct tags, enum constants and extern declarations inside a block.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct S { int a; }; enum { Q = 1 }; int x = 1;
void test(void) {
{ struct S { char b[9]; }; T(1, sizeof(struct S) == 9); } T(2, sizeof(struct S) == 4); struct S t; t.a = 5; T(3, t.a == 5);
{ enum { Q = 7 }; T(4, Q == 7); } T(5, Q == 1); int x = 3; { extern int x; T(6, x == 1); } T(7, x == 3);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
