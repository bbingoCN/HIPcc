// A macro that only names a function-like one can be used in the arguments of itself.
#define ROUND_(n, d) (((n) + (d) - 1) / (d))
#define ROUND ROUND_
#define ROUND2 ROUND
#define PICK(x) TWICE
#define TWICE(x) ((x) * 2)
#define STR_(...) #__VA_ARGS__
#define STR(...) STR_(__VA_ARGS__)
#define f g
#define g(x) f(x)
static int same(const char *a, const char *b) { for (;;) { while (*a == ' ') a++; while (*b == ' ') b++; if (*a != *b) return 0; if (!*a) return 1; a++, b++; } }
int main(void) {
    if (ROUND(ROUND(100, 8), 4) != 4) return 1;
    if (ROUND2(ROUND(ROUND2(1000, 3), 3), ROUND(4, 2)) != 56) return 2;
    if (PICK(1)(PICK(2)(3)) != 12) return 3;
    if (!same(STR(f(1)), "g(1)")) return 4;
    if (!same(STR(ROUND(ROUND(a, b), c)), "((((((a) + (b) - 1) / (b))) + (c) - 1) / (c))")) return 5;
    return 0;
}
