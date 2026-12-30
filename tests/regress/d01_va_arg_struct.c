/* va_arg of a struct of up to 16 bytes always reads the stack, although such a struct is passed in registers.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
struct p { int x, y; }; struct q { double a; int b; };
int f(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); struct p p = __builtin_va_arg(ap, struct p); struct q q = __builtin_va_arg(ap, struct q); int e = __builtin_va_arg(ap, int); __builtin_va_end(ap); return p.x + p.y * 10 + (int)q.a * 100 + q.b * 1000 + e * 10000; }
void test(void) {
struct p p = { 1, 2 }; struct q q = { 3, 4 }; T(1, f(0, p, q, 5) == 54321);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
