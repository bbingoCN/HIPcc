// What the optimizer knows about registers, flags and the stack when it rewrites code. main returns the failed check.
__attribute__((noinline)) static long opaque(long x) { __asm__("" : "+r"(x)); return x; }

// After a struct is copied, the register that pointed to it is behind it.
struct big { long v[40]; };
__attribute__((noinline)) static long copy_and_read(struct big *to, struct big *from) { *to = *from; return to->v[1] * 100 + from->v[1]; }

// Each function gets a stack that is aligned to 16 bytes, wherever the call is: with values on the stack, with
// arguments there, and in copies of functions.
__attribute__((noinline)) static long aligned(long x) { return ((long)__builtin_frame_address(0) & 15) ? -100000 : x; }
__attribute__((noinline)) static long aligned8(long a, long b, long c, long d, long e, long f, long g, long h) { return ((long)__builtin_frame_address(0) & 15) ? -100000 : a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8; }
__attribute__((noinline)) static long aligned7(long a, long b, long c, long d, long e, long f, long g) { return ((long)__builtin_frame_address(0) & 15) ? -100000 : a + b + c + d + e + f - g; }
static inline long copied(long x) { return x + aligned(x + 1); }
static inline long copied8(long x) { return x + aligned8(1, 1, 1, 1, 1, 1, x, aligned7(x, 1, 1, 1, 1, 1, 5)); }
static long in_expressions(long v) {
    return v + (v * 2 + copied(v)) * 3 + (v + (v ^ (v + (v - copied(v + 2))))) + copied8(v) + (v - (v * copied8(v + 1)));
}

// The flags of an operation stand for its result, but not for a signed comparison of it with 0 after an overflow.
static int after_add(int a, int b) { int s = (int)((unsigned)a + (unsigned)b); return (s > 0) * 1 + (s >= 0) * 2 + (s < 0) * 4 + (s == 0) * 8; }
static int after_add64(long a, long b) { long s = (long)((unsigned long)a + (unsigned long)b); return (s > 0) * 1 + (s >= 0) * 2 + (s < 0) * 4 + (s == 0) * 8; }

// Comparisons of extended values, of which the lower half is enough only if both are extended alike.
static int mixed(int a, unsigned b) { return ((long)a < (long)b) * 1 + ((long)a == (long)b) * 2 + ((unsigned long)b > 0x7fffffffUL) * 4; }
static int both_unsigned(unsigned a, unsigned b) { return (long)a < (long)b; }

int main(void) {
    static struct { struct big from, behind, to; } s;
    for (int i = 0; i < 40; i++) s.from.v[i] = i + 1;
    if (copy_and_read(&s.to, &s.from) != 202) return 1;
    if (in_expressions(opaque(3)) != -146) return 3;
    if (after_add(opaque(0x7fffffff), opaque(1)) != 4 || after_add(opaque(-2147483647 - 1), opaque(-1)) != 3 || after_add(opaque(-5), opaque(5)) != 10) return 4;
    if (after_add64(opaque(0x7fffffffffffffffL), opaque(1)) != 4 || after_add64(opaque(-0x7fffffffffffffffL - 1), opaque(-1)) != 3 || after_add64(opaque(-5), opaque(5)) != 10) return 5;
    if (mixed(opaque(-1), opaque(0xffffffffL)) != 5 || mixed(opaque(7), opaque(7)) != 2 || mixed(opaque(-1), opaque(1)) != 1 || both_unsigned(opaque(0xffffffffL), opaque(1)) != 0) return 2;
    return 0;
}
