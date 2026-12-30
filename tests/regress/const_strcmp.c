// __builtin_strcmp of two constants is one: Linux chooses an operator with it, and nothing defines no_such_operator().
extern void no_such_operator(void);
#define CMP(a, op, b) ({ int r = 0; if (!__builtin_strcmp(op, "<")) r = (a) < (b); else if (!__builtin_strcmp(op, "<=")) r = (a) <= (b); else if (!__builtin_strcmp(op, ">")) r = (a) > (b); else no_such_operator(); r; })
int order[2 + __builtin_strcmp("a", "b")];
static int less(int a, int b) { return CMP(a, "<", b) * 4 + CMP(a, "<=", b) * 2 + CMP(a, ">", b); }
static int same(const char *a, const char *b) { return __builtin_strcmp(a, b) == 0; }
int strcmp(const char *a, const char *b) { while (*a && *a == *b) a++, b++; return (unsigned char)*a - (unsigned char)*b; }
int main(void) {
    if (less(1, 2) != 6 || less(2, 2) != 2 || less(3, 2) != 1) return 1;
    if (sizeof order != sizeof(int)) return 2;
    if (!__builtin_constant_p(__builtin_strcmp("ab" "c", "abc")) || __builtin_strcmp("ab" "c", "abc") != 0) return 3;
    if (!same("x", "x") || same("x", "y")) return 4;
    if (!(__builtin_strcmp("\xff", "a") > 0) || !(__builtin_strcmp("", "a") < 0)) return 5;
    return 0;
}
