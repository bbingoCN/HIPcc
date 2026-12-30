// __func__ in a static initializer and in inlined functions, attributes inside a declarator.
typedef unsigned long u64;
static int same(const char *a, const char *b) { while (*a && *a == *b) a++, b++; return *a == *b; }
static inline const char *who(void) { return __func__; }
static inline __attribute__((always_inline)) const char *who_asm(void) { __asm__("nop"); return __func__; }
static const char *traced(void) { return ({ static const char *p __attribute__((used, section("strs"))) = __func__; p; }); }
struct h { u64 before; long (__attribute__((unused)) *addr)(u64, void *); u64 (*plain)(u64); u64 after; };
static long add(u64 a, void *b) { return a + (long)b; }
static u64 twice(u64 a) { return 2 * a; }
int main(void) {
    struct h h = { 1, add, twice, 7 };
    if (!same(who(), "who") || !same(who_asm(), "who_asm") || !same(__func__, "main")) return 1;
    if (!same(traced(), "traced")) return 2;
    if (sizeof h != 32 || h.addr(2, (void *)3) != 5 || h.plain(4) != 8 || h.after != 7) return 3;
    return 0;
}
