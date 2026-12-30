/* sizeof(name) uses the typedef although a variable of that name hides it.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
typedef unsigned char u8;
void test(void) {
int u8 = 5; T(1, sizeof(u8) == 4); T(2, u8 == 5);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
