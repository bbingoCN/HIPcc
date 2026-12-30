/* __attribute__((constructor)) and destructor functions are never registered.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int c; __attribute__((constructor)) static void init(void) { c = 5; }
void test(void) {
T(1, c == 5);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
