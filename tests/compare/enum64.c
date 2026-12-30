/* Enum constants that don't fit in an int: the whole enum gets a 64-bit type (tmux's key codes). */
#include <stdio.h>
typedef unsigned long long key;
enum { A = 0x100000000ULL, B, C = 0x200000005ULL };
enum small { S = 5 };
struct t { const char *n; key k; };
static const struct t tab[] = { { "a", A }, { "b", B }, { "c", C } };
static key get(int i) { return i == 0 ? A : i == 1 ? B : C; }
static const char *sw(key k) { switch (k) { case A: return "A"; case B: return "B"; case C: return "C"; case 1: return "one"; } return "?"; }
static void var(int n, ...) { __builtin_va_list ap; __builtin_va_start(ap, n); while (n--) printf(" %llx", __builtin_va_arg(ap, key)); __builtin_va_end(ap); puts(""); }
int main(void) {
    key k = B; volatile key v = C;
    printf("sizeof %d %d %d\n", (int)sizeof A, (int)sizeof C, (int)sizeof S);
    printf("== %d %d %d\n", k == B, B == k, v == C);
    printf("!= %d %d\n", k != B, get(2) != C);
    printf("< %d >= %d\n", k < C, v >= C);
    printf("& %llx | %llx + %llx\n", k & B, (key)1 | A, B + (key)1);
    printf("tab %llx %llx %llx\n", tab[0].k, tab[1].k, tab[2].k);
    printf("switch %s%s%s%s\n", sw(A), sw(B), sw(C), sw(1));
    printf("shift %llx %llx\n", (key)(A >> 4), (key)(B << 1));
    if (k == A || k == B) puts("if ok");
    if (k == B) puts("if one"); else puts("else");
    k = A; printf("assign %llx %d\n", k, k > 0xffffffffULL);
    var(2, A, C);
    return 0;
}
