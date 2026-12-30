// Copies of a small constant size are done in place: this has no memcpy to call.
void *memcpy(void *d, const void *s, unsigned long n) { __builtin_trap(); }
void *memmove(void *d, const void *s, unsigned long n) { __builtin_trap(); }
static unsigned char from[80], to[80];
static int calls;
static unsigned char *at(unsigned char *p) { calls++; return p; }
#define CHECK(n) do { \
    for (int i = 0; i < 80; i++) from[i] = (unsigned char)(i * 7 + n), to[i] = 0xAA; \
    if (__builtin_memcpy(at(to) + 3, at(from) + 1, n) != to + 3) return n + 1; \
    for (int i = 0; i < 80; i++) if (to[i] != (i >= 3 && i < 3 + n ? from[i - 2] : 0xAA)) return n + 1; \
} while (0)
struct s { int a; char b; short c; };
int main(void) {
    CHECK(0); CHECK(1); CHECK(2); CHECK(3); CHECK(4); CHECK(5); CHECK(6); CHECK(7); CHECK(8); CHECK(9); CHECK(12); CHECK(15); CHECK(16); CHECK(31); CHECK(63); CHECK(64);
    if (calls != 32) return 100;
    struct s x = { 1, 2, 3 }, y;
    __builtin_memcpy(&y, &x, sizeof y);
    if (y.a != 1 || y.b != 2 || y.c != 3) return 101;
    double d = 1.5; unsigned long bits;
    __builtin_memcpy(&bits, &d, sizeof(d));
    if (bits != 0x3FF8000000000000ul) return 102;
    unsigned u = 0x01020304;
    __builtin_memmove((char *)&u, (char *)&u + 1, 2);
    if (u != 0x01020203) return 103;
    return 0;
}
