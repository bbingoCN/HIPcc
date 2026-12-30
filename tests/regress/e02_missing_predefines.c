/* Predefined macros of gcc that are missing, so they count as undefined names (0).
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
#if !defined __DBL_MAX__ || !defined __SIZE_MAX__ || !defined __INT64_MAX__ || !defined __DBL_MANT_DIG__ || !defined __WCHAR_MAX__
T(1, 0);
#endif
#if !defined __GCC_HAVE_SYNC_COMPARE_AND_SWAP_4 || !defined __VERSION__ || !defined __GNUC_PATCHLEVEL__ || !defined __SSE2__ || !defined __gnu_linux__
T(2, 0);
#endif
#ifndef __has_attribute
T(3, 0);
#endif
T(4, sizeof(__CHAR16_TYPE__) == 2);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
