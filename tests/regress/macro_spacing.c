// Tokens that a macro puts next to each other stay two tokens.
int printf(const char *, ...);
#define NEG(x) -x
#define NEG2(x) (((-x) << 1) | 0)
#define POS(x) +x
#define ONE -1
#define SUB(a, b) a-b
#define MANY(a, b, c, d) a-b+c-d
#define ADD1(x) x+1
#define LESS(a, b) a<b
#define AND(a, b) a&b
#define SHL_(a, b) a<<b
#define EMPTY
#define NOTHING(x) -x-1
#define STR(x) #x
#define XSTR(x) STR(x)
#define ID(x) x
int main(void) {
    int v = 5, *p = &v;
    if (NEG(-1) != 1 || NEG(ONE) != 1 || NEG2(ONE) != 2 || NEG2(-3) != 6) return 1;
    if (POS(+2) != 2 || POS(POS(2)) != 2 || NEG(NEG(NEG(-4))) != 4) return 2;
    if (SUB(1, -1) != 2 || SUB(ONE, ONE) != 0 || SUB(NEG(-2), -v) != 7) return 3;
    if (MANY(1, -2, +3, -4) != 10 || MANY(ONE, ONE, POS(ONE), ONE) != 0) return 4;
    if (ADD1(0xE) != 15 || ADD1(ID(0xE)) != 15) return 5;
    if (AND(&v, 1) == 0 && 0) return 6;
    if (NOTHING(EMPTY) != 2 - 1 && NOTHING(-3) != 2) return 7;
    if (NOTHING(-3) != 2) return 8;
    if (SUB(v, *p) != 0 || SUB(v, -*p) != 10) return 9;
    const char *s = XSTR(NEG(-1)), *w = "--1";
    while (*s && *s == *w) s++, w++;
    if (*s != *w) return 10;
    return v == 5 ? 0 : 11;
}
