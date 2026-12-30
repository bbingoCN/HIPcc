/* Inline asm: "x" operands get a general register, so the assembler rejects the file.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
double x = 2.25, y; __asm__("sqrtsd %1, %0" : "=x"(y) : "x"(x)); T(1, y == 1.5);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
