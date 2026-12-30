/* About a third of the decimal double literals are off by one unit in the last place.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
double g = 22.9;
void test(void) {
T(1, 22.9 == 0x1.6e66666666666p+4); T(2, 0.3 == 0x1.3333333333333p-2); T(3, 1.5e-3 == 0x1.89374bc6a7efap-10);
T(4, 3.14159265358979323846 == 0x1.921fb54442d18p+1); T(5, 1e23 == 0x1.52d02c7e14af6p+76); T(6, g == 0x1.6e66666666666p+4);
T(7, 2.2250738585072014e-308 == 0x1p-1022); T(8, 5e-324 > 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
