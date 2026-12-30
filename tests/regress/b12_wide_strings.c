/* L"", u"", U"" and \\u escapes.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
int w[] = L"ab\x1234"; const int *wp = L"hi"; unsigned short u16[] = u"hi"; unsigned u32[] = U"hi"; char u8[] = "\u00e9";
void test(void) {
int l[] = L"xy"; T(1, w[2] == 0x1234); T(2, wp[1] == 'i'); T(3, sizeof u16 == 6 && u16[1] == 'i'); T(4, sizeof u32 == 12 && u32[1] == 'i'); T(5, sizeof u8 == 3 && (unsigned char)u8[0] == 0xc3); T(6, l[1] == 'y'); T(7, sizeof(L"abc") == 16);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
