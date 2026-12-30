// A constant argument is converted to the type of its parameter, also when the function is inlined early because of an
// asm that may need the constant.
#define INLINE static inline __attribute__((always_inline))
INLINE int narrow(unsigned char c, long v) {
    long x = 1, y = 0;
    asm("andq %1, %0" : "+r"(x) : "g"(y) : "cc");
    return x == 0 && !(c || v);
}
INLINE long value(short s, unsigned u, _Bool b, int n) {
    long r = 0;
    asm("addq %1, %0" : "+r"(r) : "er"((long)s) : "cc");
    if (u > 0xffffffffu - 5) r += 100;
    if (b == 1) r += 1000;
    return n < 0 ? r + 10000 : r;
}
INLINE double real(double d, float f) {
    int x = 0;
    asm("addl %1, %0" : "+r"(x) : "g"(1) : "cc");
    return d + f + x;
}
int main(void) {
    if (!narrow(0x80000000u, 0)) return 1;
    if (!narrow(256, 0)) return 2;
    if (narrow(257, 0)) return 3;
    if (value(0x12345, -1, 7, 0xffffffffu) != 0x2345 + 11100) return 4;
    if (value(0xffff, 5, 0, 1) != -1) return 5;
    return real(3, 2) == 6 ? 0 : 6;
}
