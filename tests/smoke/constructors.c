/* constructor and destructor functions, in order of their priority; _exit() in the last one gives the result. */
int printf(const char *, ...); void _exit(int);
static int n; static int order(int k) { n = n * 10 + k; return n; }
__attribute__((constructor)) static void a(void) { order(3); }
static void __attribute__((__constructor__(205))) c(void) { order(2); }
__attribute__((constructor(201))) void b(void) { order(1); }
static void d(void) __attribute__((constructor)); static void d(void) { order(4); }
__attribute__((destructor)) static void e(void) { order(6); }
static void __attribute__((destructor(201))) f(void) { order(7); _exit(n != 1234567 && n != 1243567); }
int main(void) { order(5); return 1; }
