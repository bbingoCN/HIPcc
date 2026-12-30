// Asm outside of functions, and asm whose parts reach across functions and sections.
int real(int x) { return x + 1; }
extern int other(int), weak_one(void) __attribute__((weak)), table[], squares[], late_value[];
extern const char text[];
__asm__(".globl other\n.set other, real");                       // a second name for a C function
static int inner(void) { return 5; }
__asm__(".globl inner");
int (*keep)(void) = inner;
__asm__(".macro square n\n.long \\n * \\n\n.endm\n"
        ".data\n.globl squares\nsquares:\n.irp i, 0, 1, 2, 3, 4\nsquare \\i\n.endr\n.text");
__asm__(".pushsection .rodata\n.globl text\ntext: .ascii \"a;b#c\"; .byte 0; .popsection");
__asm__(".data; .globl late_value; late_value: .long LATE, 1 + 2 << 3, -(3 > 2); .set LATE, 42; .text");

// More statements than there are entries for them, and more text than the first table holds
#define V1(n) __asm__(".data\n.long " #n "\n.text\n/* some text that only takes up room: ........................................................ */");
#define V8(n) V1(n) V1(n + 1) V1(n + 2) V1(n + 3) V1(n + 4) V1(n + 5) V1(n + 6) V1(n + 7)
#define V64(n) V8(n) V8(n + 8) V8(n + 16) V8(n + 24) V8(n + 32) V8(n + 40) V8(n + 48) V8(n + 56)
__asm__(".data\n.balign 4\n.globl table\ntable:\n.text");
V64(0) V64(64) V64(128) V64(192)

static int shifted(void) { int r; __asm__("movl $(1 + 2 << 3), %0" : "=r"(r)); return r; } // shifts bind tighter than sums
#define I8(x) x x x x x x x x
static int long_text(void) { int r; __asm__("xorl %0, %0\n\t" I8(I8(I8(I8("incl %0\n\t")))) : "=&r"(r)); return r; }
static double clobbered(double a, double b) {
    double r;
    __asm__("xorps %%xmm0, %%xmm0\n\txorps %%xmm1, %%xmm1\n\tmovapd %1, %0\n\tsubsd %2, %0" : "=&x"(r) : "x"(a), "x"(b) : "ymm0", "zmm1");
    return r;
}
struct entry { int from, to, kind; };
static int noted(int x, const struct entry **e) {
    __asm__ goto("1: test %0, %0\n\tjz %l2\n\tleaq 2f(%%rip), %%rax\n\tmovq %%rax, (%1)\n\t"
                 ".pushsection .rodata.entries, \"a\"\n\t.balign 4\n2: .long 1b - ., %l2 - ., 7\n\t.popsection" : : "r"(x), "r"(e) : "cc", "rax", "memory" : zero);
    return 1;
zero:
    return 0;
}
// The longer of two instructions sets the size of both, as in Linux's ALTERNATIVE
static int padded(void) {
    int size;
    __asm__("661: nop\n662:\n\t.skip -(((665f-664f)-(662b-661b)) > 0) * ((665f-664f)-(662b-661b)), 0x90\n663:\n\tmovl $(663b-661b), %0\n\t"
            ".pushsection .rodata.alt, \"ax\"\n664: movabs $0x123456789abcdef0, %%rax\n665:\n\t.popsection" : "=r"(size));
    return size;
}

int main(void) {
    const struct entry *e = 0;
    if (other(1) != 2 || keep() != 5) return 1;
    if (squares[0] + squares[1] + squares[2] + squares[3] + squares[4] != 30) return 2;
    if (text[0] != 'a' || text[1] != ';' || text[3] != '#' || text[5]) return 3;
    if (late_value[0] != 42 || late_value[1] != 17 || late_value[2] != 1) return 4;
    for (int i = 0; i < 256; i++) if (table[i] != i) return 5;
    if (shifted() != 17) return 6;
    if (long_text() != 4096) return 7;
    if (clobbered(9.0, 4.0) != 5.0) return 8;
    if (noted(0, &e) || !noted(1, &e) || !e || e->kind != 7) return 9;
    if ((const char *)&e->to + e->to <= (const char *)&e->from + e->from) return 10; // the label comes after the test
    if (padded() != 10) return 11;
    if (weak_one) return 12;
    return 0;
}
