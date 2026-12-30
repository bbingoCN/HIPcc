/* long double (x87), __int128 and _Float128: operators, conversions, constants and static initializers. */
int printf(const char *, ...);
typedef __int128 i128; typedef unsigned __int128 u128; typedef long double ld;
static int bad; static void T(int n, int ok) { if (!ok) { printf("check %d failed\n", n); bad = 1; } }
static int id(int x) { return x; } static ld lid(ld x) { return x; }
static ld g1 = 1.5L, g2 = 1.0L / 3 + 2, g3 = -7, tab[3] = { 1, 2.5, 0.1L }; static u128 u1 = (u128)3 << 64, u2 = ~(u128)0 / 7; static i128 n1 = -5; struct { char c; ld v; i128 w; } st = { 1, 2.25L, -1 };
static ld third(void) { return 1.0L / 3; }
int main(void) {
    unsigned char *b = (unsigned char *)&g1; T(1, b[9] == 0x3f && b[8] == 0xff && b[7] == 0xc0 && b[0] == 0); T(2, sizeof(ld) == 16);
    ld one = id(1), t = third(); T(3, g2 == t + 2); T(4, g3 == -7 && tab[1] == 2.5L && tab[2] == 0.1L && tab[2] != 0.1); T(5, one / 3 == t && one / 3 != 1.0 / 3);
    T(6, (one + 1e-19L) != one); T(7, 18446744073709551615.0L == (ld)~0ul); T(8, (unsigned long)(ld)~0ul == ~0ul); T(9, (int)lid(-3.99L) == -3); T(10, (float)lid(0.1L) == 0.1f && (double)lid(0.1L) == 0.1);
    ld x = 5; T(11, x++ == 5 && x == 6 && --x == 5); x *= 2; x -= 0.5; x /= 4; T(12, x == 2.375L); T(13, -x < 0 && !(x < x) && x >= x && x != 0 && !!x && (x ? 1 : 0)); if (!x) T(14, 0);
    ld nan = lid(0) / lid(0); T(15, nan != nan && !(nan == nan) && !(nan < 1) && !(nan >= 1)); T(16, 0x1.8p3L == 12 && 1e4900L > 1e4899L);
    T(17, id(1) + 0.5L == 1.5L && (id(0) ? 1 : 2.5L) == 2.5L && sizeof(id(0) ? 1 : 2.5L) == 16); ld a[3] = { 1, 2, 3 }, s = 0; for (ld *p = a; p < a + 3; p++) s += *p; T(18, s == 6); T(19, (_Bool)lid(0.1L) == 1 && (_Bool)lid(0) == 0);
    u128 u = (u128)id(5) << 64; T(30, (unsigned long)(u >> 64) == 5 && (unsigned long)u == 0); u128 c = ~0ul; c += 1; T(31, c >> 64 == 1 && (unsigned long)c == 0);
    i128 n = id(-5); T(32, n < 0 && (long)(n * 3 >> 64) == -1 && (long)(n * 3) == -15); T(33, (unsigned long)((u | 7) >> 64) == 5 && (u | 7) % 10 == 7); T(34, (unsigned long)(u / 5 >> 64) == 1); T(35, u1 >> 64 == 3 && u2 * 7 + 3 == ~(u128)0 && n1 == -5);
    T(36, n / 2 == -2 && n % 2 == -1 && -n == 5 && ~n == 4 && !(i128)0 && !!n); T(37, n > -6 && n <= -5 && !(n < -5) && n != 5 && (u128)n > u); T(38, n >> 1 == -3 && n >> 100 == -1 && (u128)n >> 127 == 1); int k = 70; T(39, ((i128)1 << k >> k) == 1 && 1ul << (i128)3 == 8);
    T(40, (double)u == 5 * 18446744073709551616.0 && (ld)n == -5 && (float)n == -5 && (i128)lid(-1e20L) == -(i128)100000000000000000000.0L && (u128)1e30 >> 64 != 0); n++; T(41, n == -4 && n-- == -4 && n == -5); n ^= n; T(42, n == 0 && (u128)(id(-1)) >> 64 == ~0ul);
    char buf[4] = "abc"; T(43, buf[(i128)id(1)] == 'b' && *(buf + (u128)2) == 'c'); u128 m = ((u128)0x1234567890abcdef << 64 | 0xfedcba0987654321) * 0x1000000000000001ul; T(44, (unsigned long)(m >> 64) == 0x1222221929222222ul && (unsigned long)m == 0xedcba0987654321ul);
    T(50, st.c == 1 && st.v == 2.25L && st.w == -1);
    __float128 q = id(3); q = q / 2 + 1; T(60, q == 2.5 && q > 2 && -q < 0 && (int)q == 2 && (double)(q * q) == 6.25 && sizeof q == 16); static _Float128 sq = 1.25; T(61, sq + sq == 2.5L);
    return bad;
}
