/* More than 10 nested macro calls, or a chain of more than 19 macros, are left unexpanded.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
#define M(x) (x + 1)
#define A0(x) (x)
#define A1(x) A0(x + 1)
#define A2(x) A1(x + 1)
#define A3(x) A2(x + 1)
#define A4(x) A3(x + 1)
#define A5(x) A4(x + 1)
#define A6(x) A5(x + 1)
#define A7(x) A6(x + 1)
#define A8(x) A7(x + 1)
#define A9(x) A8(x + 1)
#define A10(x) A9(x + 1)
#define A11(x) A10(x + 1)
#define A12(x) A11(x + 1)
#define A13(x) A12(x + 1)
#define A14(x) A13(x + 1)
#define A15(x) A14(x + 1)
#define A16(x) A15(x + 1)
#define A17(x) A16(x + 1)
#define A18(x) A17(x + 1)
#define A19(x) A18(x + 1)
#define A20(x) A19(x + 1)
#define A21(x) A20(x + 1)
#define A22(x) A21(x + 1)
#define A23(x) A22(x + 1)
#define A24(x) A23(x + 1)
#define A25(x) A24(x + 1)
void test(void) {
T(1, M(M(M(M(M(M(M(M(M(M(M(M(M(M(0)))))))))))))) == 14); T(2, A25(0) == 25);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
