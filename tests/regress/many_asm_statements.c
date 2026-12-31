// Ten thousand asm statements outside of functions, whose text is written by many workers at the same time: all of it is
// there, in the same order.
#define ONE(n) __asm__(".pushsection numbers, \"a\"\n" "\t.long " #n "\n" "\t.popsection");
#define TEN(n) ONE(n##0) ONE(n##1) ONE(n##2) ONE(n##3) ONE(n##4) ONE(n##5) ONE(n##6) ONE(n##7) ONE(n##8) ONE(n##9)
#define HUNDRED(n) TEN(n##0) TEN(n##1) TEN(n##2) TEN(n##3) TEN(n##4) TEN(n##5) TEN(n##6) TEN(n##7) TEN(n##8) TEN(n##9)
#define THOUSAND(n) HUNDRED(n##0) HUNDRED(n##1) HUNDRED(n##2) HUNDRED(n##3) HUNDRED(n##4) HUNDRED(n##5) HUNDRED(n##6) HUNDRED(n##7) HUNDRED(n##8) HUNDRED(n##9)
extern const int __start_numbers[], __stop_numbers[];
static int only_in_asm = 5; // a name that only the text mentions stays
__asm__(".pushsection pointers, \"aw\"\n\t.quad only_in_asm\n\t.popsection");
extern int *__start_pointers[];
THOUSAND(1) THOUSAND(2) THOUSAND(3) THOUSAND(4)
static int between(int x) { return x + 1; }
THOUSAND(5) THOUSAND(6) THOUSAND(7) THOUSAND(8) THOUSAND(9)
THOUSAND(10)

int main(void) {
    if (__stop_numbers - __start_numbers != 10000) return 1;
    for (int i = 0; i < 10000; i++) if (__start_numbers[i] != 1000 + i) return 2;
    if (between(1) != 2) return 3;
    return *__start_pointers[0] == 5 ? 0 : 4;
}
