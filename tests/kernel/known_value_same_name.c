// Variables of the same name in blocks that follow do not change the value of this one, which the asm needs as a constant.
extern int __start_numbers[], __stop_numbers[];
#define NOTE(n) do { __auto_type flags = 256 | (n); do { __asm__ volatile(".pushsection numbers,\"aw\"\n .long %c0\n .popsection" : : "i"(flags)); } while (0); } while (0)
#define NOTE_INT(n) do { const int flags = 512 | (n); do { __asm__ volatile(".pushsection numbers,\"aw\"\n .long %c0\n .popsection" : : "i"(flags)); } while (0); } while (0)
#define CHECK(c) ({ int r = !!(c); if (__builtin_expect(!!(r), 0)) NOTE(__LINE__); r; })
static int changes(int x) { int k = 5; if (x) k = 7; { int k = 9; x += k; } int *p = &x; *p = *p + k; return x; }
__attribute__((noinline)) int f(int x) {
    if (CHECK(x == 1)) return 1;
    if (CHECK(x > 5)) return 2;
    NOTE_INT(1); NOTE_INT(2);
    while (x-- > 0) { if (CHECK(x == 3)) return 3; NOTE(4); }
    return 0;
}
int main(void) {
    if (f(1) != 1 || f(9) != 2 || f(2) != 0 || f(5) != 3) return 1;
    if (changes(0) != 14 || changes(1) != 17) return 2;
    int sum = 0;
    for (int *n = __start_numbers; n < __stop_numbers; n++) sum += *n;
    return sum == 256 * 4 + 512 * 2 + (8 + 9 + 11) + 4 + 1 + 2 ? 0 : 3;
}
