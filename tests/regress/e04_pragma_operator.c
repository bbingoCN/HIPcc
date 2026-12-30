/* _Pragma("pack(push, 1)") is ignored.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
_Pragma("pack(push, 1)") struct e { char c; long i; }; _Pragma("pack(pop)")
void test(void) {
T(1, sizeof(struct e) == 9);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
