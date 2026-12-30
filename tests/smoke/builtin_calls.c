// Builtins of gcc, both the ones that are calls to the library and the ones that are code.
#include <stddef.h>

typedef struct { char c; int i; long l; void *p; short s; } Box;
static int calls;
static int once(int v) { calls++; return v; }

static int atomics(void) {
    Box b = { 1, 2, 3, &b, 4 }, *q = &b;
    int i, e = 9, n = 7;
    long l;
    if (__atomic_load_n(&q->i, 5) != 2 || __atomic_load_n(&q->p, 2) != &b || __atomic_load_n(&q->c, 0) != 1) return 1;
    __atomic_store_n(&q->l, -5L, 3); __atomic_store_n(&q->c, 300, 0);
    if (b.l != -5 || b.c != 44 || b.i != 2) return 2;
    __atomic_load(&q->i, &i, 5); __atomic_store(&q->i, &n, 5); __atomic_exchange(&q->i, &i, &e, 5);
    if (i != 2 || e != 7 || b.i != 2) return 3;
    if (__atomic_fetch_add(&q->i, 5, 5) != 2 || __atomic_add_fetch(&q->i, 5, 5) != 12 || __atomic_fetch_sub(&q->s, 1, 5) != 4 || b.s != 3) return 4;
    if (__atomic_fetch_or(&q->i, 3, 5) != 12 || __atomic_and_fetch(&q->i, 6, 5) != 6 || __atomic_fetch_xor(&q->i, 5, 5) != 6 || __atomic_fetch_nand(&q->i, 1, 5) != 3 || b.i != -2) return 5;
    e = -2;
    if (!__atomic_compare_exchange_n(&q->i, &e, 70, 0, 5, 5) || b.i != 70) return 6;
    if (__atomic_compare_exchange_n(&q->i, &e, 80, 0, 5, 5) || b.i != 70 || e != 70) return 7;
    b.c = 0;
    if (__atomic_test_and_set(&q->c, 5) || !__atomic_test_and_set(&q->c, 5)) return 8;
    __atomic_clear(&q->c, 5); if (b.c) return 9;
    __atomic_thread_fence(5); __atomic_signal_fence(5); __sync_synchronize();
    if (__sync_fetch_and_add(&q->l, 7) != -5 || __sync_sub_and_fetch(&q->l, 1) != 1) return 10;
    if (!__sync_bool_compare_and_swap(&q->l, 1, 1L << 40) || __sync_val_compare_and_swap(&q->l, 1, 2) != 1L << 40) return 11;
    if (__sync_lock_test_and_set(&q->i, 3) != 70 || b.i != 3) return 12;
    __sync_lock_release(&q->i); if (b.i) return 13;
    if (__atomic_fetch_add(&q->i, once(4), 5) || calls != 1 || b.i != 4) return 14; // the operand is evaluated once
    l = __atomic_exchange_n(&q->l, 5, 5); if (l != 1L << 40) return 15;
    if (!__atomic_always_lock_free(sizeof(long), 0) || !__atomic_is_lock_free(4, &q->i)) return 16;
    return 0;
}
static int overflow(void) {
    int i; unsigned u; long l; signed char c;
    if (!__builtin_add_overflow(2147483647, 1, &i) || i != -2147483647 - 1) return 1;
    if (__builtin_add_overflow(2147483647, 1, &l) || l != 2147483648L) return 2;
    if (!__builtin_sub_overflow(3u, 5u, &u) || u != 4294967294u || __builtin_sub_overflow(3u, 5u, &l) || l != -2) return 3;
    if (!__builtin_mul_overflow(1L << 40, 1L << 30, &l) || __builtin_mul_overflow(-6, 7, &c) || c != -42 || !__builtin_mul_overflow(60, 7, &c)) return 4;
    if (!__builtin_sadd_overflow(2147483647, 1, &i) || __builtin_smull_overflow(3L, 4L, &l) || l != 12 || !__builtin_usub_overflow(1, 2, &u)) return 5;
    return 0;
}
static int numbers(double zero) {
    double nan = __builtin_nan(""), inf = __builtin_inf();
    if (__builtin_isnan(1.0) || !__builtin_isnan(nan) || !__builtin_isinf(-inf) || __builtin_isinf_sign(-inf) != -1 || __builtin_isfinite(inf) || !__builtin_isnormal(1e-300)) return 1;
    if (!__builtin_signbit(-zero) || __builtin_signbitf(1.5f) || __builtin_copysign(2.0, -zero) != -2.0 || __builtin_fabs(-2.5) != 2.5 || __builtin_fabsl(-2.5L) != 2.5L) return 2;
    if (__builtin_fpclassify(0, 1, 2, 3, 4, nan) != 0 || __builtin_fpclassify(0, 1, 2, 3, 4, inf) != 1 || __builtin_fpclassify(0, 1, 2, 3, 4, 1.0) != 2 || __builtin_fpclassify(0, 1, 2, 3, 4, 4e-320) != 3 || __builtin_fpclassify(0, 1, 2, 3, 4, zero) != 4) return 3;
    if (!__builtin_isunordered(1.0, nan) || __builtin_isgreater(1.0, nan) || !__builtin_isless(1.0, 2.0) || __builtin_islessgreater(2.0, 2.0)) return 4;
    if (__builtin_huge_val() != inf || __builtin_inff() != (float)inf || __builtin_infl() != (long double)inf) return 5;
    return 0;
}
static int library(void) {
    char b[32], *e;
    if (__builtin_strcmp("a", "b") >= 0 || __builtin_strncmp("ab", "ac", 1) || *__builtin_strchr("abc", 'b') != 'b' || *__builtin_strrchr("abab", 'a') != 'a') return 1;
    e = __builtin_stpcpy(b, "xy"); if (e != b + 2 || *(__builtin_stpcpy(b, "xyz") - 1) != 'z') return 2;
    if (__builtin_sprintf(b, "%d %s %.1f", 42, "s", 2.5) != 8 || __builtin_strcmp(b, "42 s 2.5") || __builtin_strlen(b) != 8) return 3;
    void *p = __builtin_malloc(8); if (!p) return 4; __builtin_memset(p, 1, 8); if (*(long *)p != 0x0101010101010101L) return 5; __builtin_free(p);
    if (__builtin_abs(-3) != 3 || __builtin_labs(-4L) != 4 || __builtin_toupper('a') != 'A' || __builtin_isdigit('x')) return 6;
    if (__builtin_floor(2.5) != 2.0 || __builtin_sqrt(2.25) != 1.5 || __builtin_fmaxf(1.0f, 2.0f) != 2.0f) return 7;
    return 0;
}
static int bits(void) {
    if (__builtin_popcount(255) != 8 || __builtin_popcountl(-1L) != 64 || __builtin_clz(1) != 31 || __builtin_clzl(1) != 63 || __builtin_ctz(8) != 3 || __builtin_ctzll(1ull << 40) != 40) return 1;
    if (__builtin_ffs(0) || __builtin_ffsl(1L << 33) != 34 || __builtin_parity(7) != 1 || __builtin_parityl(3L << 40) || __builtin_clrsb(1) != 30 || __builtin_clrsbl(-1L) != 63) return 2;
    if (__builtin_bswap16(0x1234) != 0x3412 || __builtin_bswap32(0x12345678u) != 0x78563412u || __builtin_bswap64(1) != 1ull << 56) return 3;
    if (*(int *)__builtin_assume_aligned("\1\0\0", 1) != 1 || __builtin_expect_with_probability(5, 1, 0.5) != 5 || __builtin_classify_type(1.0) != 8 || __builtin_classify_type(1) != 1) return 4;
    return 0;
}

__attribute__((noinline)) static void *caller(void) { return __builtin_return_address(1); }
__attribute__((noinline)) static int frames(void) {
    void *own = __builtin_return_address(0), *up = caller();
    return own != up || *(void **)__builtin_frame_address(1) != __builtin_frame_address(2) || __builtin_frame_address(0) == __builtin_frame_address(1);
}
static int types(void) {
    float f = 0;
    return sizeof(__builtin_inff()) != 4 || sizeof(__builtin_nanf("")) != 4 || sizeof(__builtin_expect(1, 1)) != 8 || __builtin_expect(0.5, 1) || !_Generic(__builtin_strchr("a", 'a'), char *: 1, default: 0) || f + __builtin_inff() != __builtin_inf();
}

int main(void) {
    int r;
    if ((r = atomics())) return r;
    if ((r = overflow())) return 20 + r;
    if ((r = numbers(0.0))) return 30 + r;
    if ((r = library())) return 40 + r;
    if ((r = bits())) return 50 + r;
    if (frames()) return 61;
    if (types()) return 62;
    return 0;
}
