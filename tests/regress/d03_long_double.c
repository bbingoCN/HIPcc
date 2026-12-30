/* long double is stored and passed as a double, unlike in every library built by gcc.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
long double g = 1.5L; long double r(long double x) { return x; } int sprintf(char *, const char *, ...);
void test(void) {
unsigned char *b = (unsigned char *)&g; T(1, b[9] == 0x3f && b[8] == 0xff && b[7] == 0xc0); char s[40]; sprintf(s, "%.2Lf", 1.5L); T(2, s[0] == '1' && s[2] == '5'); T(3, r(2.5L) == 2.5L);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
