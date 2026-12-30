// A bit-field that fits in int is read as int, whatever its declared type (C99 6.3.1.1p2).
struct r {
    unsigned sign : 1, cl : 2, wide : 29;
    unsigned full : 32;
    long big : 20;
    unsigned short sh : 5;
} v = {1, 2, 3, 0xffffffffu, -3, 17};

int main(void) {
    struct r *p = &v;
    unsigned long x;
    x = p->sign << 31;
    if (x != 0xffffffff80000000ul) return 1;
    if (!(p->cl - 3 < 0) || !(p->wide - 5 < 0) || !(p->sh - 20 < 0)) return 2;
    if (p->full - 1 < 0 || p->big < 0u) return 3;
    x = -p->sign;
    if (x != ~0ul) return 4;
    x = ~p->cl;
    if (x != ~2ul) return 5;
    x = p->cl++ - 7;
    if (x != -5ul || p->cl != 3) return 6;
    x = --p->cl - 7;
    if (x != -5ul) return 7;
    x = (p->sign = 1) << 31;
    if (x != 0xffffffff80000000ul) return 8;
    p->wide = 100;
    p->wide /= -7 + 5;
    if (p->wide != ((1u << 29) - 50)) return 9;
    return 0;
}
