/* Under #pragma pack(1), `int :0` must still move to the next int boundary.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
#pragma pack(1)
struct b { int a:7; int :0; int c:3; char d; };
#pragma pack()
void test(void) {
T(1, sizeof(struct b) == 6); struct b s; T(2, (char *)&s.d - (char *)&s == 5);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
