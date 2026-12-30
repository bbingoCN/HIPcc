/* `8 ? (void *)(x * 0l) : (int *)8` must be void * unless x is constant; the kernel's __is_constexpr always says yes, so max(a++, b) counts twice.
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }
#define CONSTEXPR(x) (sizeof(int) == sizeof(*(8 ? ((void *)((long)(x) * 0l)) : (int *)8)))
#define MAX(a, b) __builtin_choose_expr(CONSTEXPR(a) && CONSTEXPR(b), (a) > (b) ? (a) : (b), ({ __typeof__(a) x_ = (a); __typeof__(b) y_ = (b); x_ > y_ ? x_ : y_; }))
void test(void) {
int a = id(5); T(1, CONSTEXPR(5)); T(2, !CONSTEXPR(a)); T(3, MAX(a++, 3) == 5); T(4, a == 6);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
