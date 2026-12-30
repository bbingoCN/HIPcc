// Functions with the attribute error have no definition: what is left of a call to one is a trap, not a symbol.
extern void __attribute__((error("bad size"))) bad_size(void);
extern __attribute__((__error__("bad mask"))) int bad_mask(int, ...);
__attribute__((error("a"), noreturn)) void both(void);
static inline long low_bit(unsigned long m) { if ((m | (m - 1)) & ((m | (m - 1)) + 1)) bad_mask(1); return m & -m; }
static int check(unsigned n) { switch (n) { case 1: return 8; case 2: return 16; default: bad_size(); } return bad_mask(2) + 1; }
static void unused(void) { both(); }
int main(void) {
    volatile unsigned long m = 0xF0;
    if (low_bit(m) != 0x10) return 1;
    if (check(2) != 16) return 2;
    return 0;
}
