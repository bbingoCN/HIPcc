/* __int128: only a 64x64 multiply and >> use both halves; <<, +, -, /, |, ~ and < work on the low 64 bits.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
unsigned __int128 g = (unsigned __int128)3 << 64;
void test(void) {
unsigned __int128 a = (unsigned __int128)id(5) << 64; T(1, (unsigned long)(a >> 64) == 5); unsigned __int128 c = 0xffffffffffffffffUL; c += 1; T(2, (unsigned long)(c >> 64) == 1);
__int128 n = id(-5); T(3, n < 0); __int128 m = n * 3; T(4, (long)(m >> 64) == -1); T(5, (unsigned long)((a | 7) >> 64) == 5); T(6, (unsigned long)(a / 5 >> 64) == 1); T(7, (unsigned long)(g >> 64) == 3);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
