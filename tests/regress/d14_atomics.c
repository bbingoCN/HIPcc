/* __sync_* and __atomic_* functions beyond load, store and exchange (link errors).
   Exit status: 0 if correct, the first failed check, or 98 if the end of test() was never reached. */
int printf(const char *, ...);
static int bad, reached;
static void T(int n, long ok) { if (ok == 1) return; printf("%d ", n); if (!bad) bad = n; }
int id(int x) { return x; }

void test(void) {
int x = 5, e = 9; T(1, __sync_fetch_and_add(&x, 3) == 5); T(2, __sync_bool_compare_and_swap(&x, 8, 9)); T(3, __atomic_compare_exchange_n(&x, &e, 4, 0, 5, 5)); T(4, __atomic_fetch_add(&x, 2, 5) == 4); T(5, __sync_add_and_fetch(&x, 1) == 7); __sync_synchronize(); T(6, __sync_lock_test_and_set(&x, 1) == 7); __sync_lock_release(&x); T(7, x == 0);
reached = 1;
}
int main(void) { test(); return reached ? bad : 98; }
