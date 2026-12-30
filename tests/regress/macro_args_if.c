// Several macro calls in a row that have #if between their arguments.
int printf(const char *, ...);
#define P(first, ...) sum(first, ##__VA_ARGS__, -1)
#define ID(x) x
#define ONE 1
static int sum(int a, ...) { __builtin_va_list l; int s = 0; __builtin_va_start(l, a); for (; a >= 0; a = __builtin_va_arg(l, int)) s = s * 10 + a; __builtin_va_end(l); return s; }
static int a(void) { return P(1,
#if ONE
    2,
#else
    3,
#endif
    4); }
static int b(void) { return P(1,
#if ID(ONE)
    2,
#else
    3,
#endif
    4); }
static int c(void) { return P(1,
#if !ID(ONE)
    2
#elif defined(ONE)
    3
#endif
    ) + P(5, 6); }
static int d(void) { int x = P(7,
#ifdef NOTHING
    8,
#endif
    9); return x + P(1
#ifdef ONE
    , 2
#endif
    ); }
int main(void) {
    if (a() != 124) return 1;
    if (b() != 124) return 2;
    if (c() != 13 + 56) return 3;
    if (d() != 79 + 12) return 4;
    return 0;
}
