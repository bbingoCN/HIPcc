// Thousands of asm statements outside of functions, which don't fit in the tables of an ordinary file. Each piece of
// text has another length, escapes of all kinds are decoded, and what follows a statement stays separate from it.
#define ONE(n) \
    asm("\t.section \"many\", \"a\"\n" \
        "\t.globl many_" #n "\n" "many_" #n ":" "\n" \
        "\t.long " #n "+1\n" "\t.asciz \"" #n "\\t\"\n" "\x09.balign 4\n" \
        "" "\011.previous");
#define TEN(n) ONE(n##0) ONE(n##1) ONE(n##2) ONE(n##3) ONE(n##4) ONE(n##5) ONE(n##6) ONE(n##7) ONE(n##8) ONE(n##9)
#define HUNDRED(n) TEN(n##0) TEN(n##1) TEN(n##2) TEN(n##3) TEN(n##4) TEN(n##5) TEN(n##6) TEN(n##7) TEN(n##8) TEN(n##9)
HUNDRED(1) HUNDRED(2) HUNDRED(3)
asm("");
static int between(void) { int r; asm("movl $41, %0\n\tincl %0" : "=r"(r)); return r; }
HUNDRED(4) HUNDRED(5) HUNDRED(6) HUNDRED(7) HUNDRED(8) HUNDRED(9)
HUNDRED(11) HUNDRED(12) HUNDRED(13) HUNDRED(14) HUNDRED(15) HUNDRED(16) HUNDRED(17) HUNDRED(18) HUNDRED(19)
__attribute__((section("own"), used)) static const char after[] = "after";

extern const char many_100[], many_163[], many_164[], many_165[], many_399[], many_400[], many_999[], many_1100[], many_1999[];
extern const char __start_many[], __stop_many[];

int main(void) {
    const char *const at[] = {many_100, many_163, many_164, many_165, many_399, many_400, many_999, many_1100, many_1999};
    const int want[] = {100, 163, 164, 165, 399, 400, 999, 1100, 1999};
    for (int i = 0; i < 9; i++) {
        if (*(const int *)at[i] != want[i] + 1) return 1 + i;
        int n = 0;
        const char *s = at[i] + 4;
        while (*s >= '0' && *s <= '9') n = n * 10 + *s++ - '0';
        if (n != want[i] || s[0] != '\t' || s[1] != 0) return 20 + i;
    }
    if (__stop_many - __start_many != 900 * 12 + 900 * 12) return 40;
    return between() == 42 && after[0] == 'a' ? 0 : 41;
}
