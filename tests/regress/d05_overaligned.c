/* Alignments above 16: locals are only 16-byte aligned, and globals are not aligned if .data comes before them.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int pad = 1; char al __attribute__((aligned(32))) = 1; static _Alignas(128) int bs; int *use = &bs;
void test(void) {
int l __attribute__((aligned(64))) = 5; _Alignas(32) char m[3]; m[0] = 1; T(1, (long)&al % 32 == 0); T(2, (long)use % 128 == 0); T(3, (long)&l % 64 == 0); T(4, (long)m % 32 == 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
