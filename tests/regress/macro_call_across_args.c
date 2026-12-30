// The name of a macro at the end of one argument and the parentheses at the start of the next one make a call.
#define ADD(a, b) ((a) + (b))
#define PLAIN(f, args) f args
#define THREE(f, nothing, args) f nothing args
#define VARIADIC(f, ...) f __VA_ARGS__
#define ALIAS ADD
#define ENDS_IN_NAME 100 + ADD
#define KEEP(x) x
#define TWICE(f, args) f args * f args
static int fn(int a, int b) { return a - b; }
int main(void) {
    if (PLAIN(ADD, (1, 2)) != 3) return 1;
    if (PLAIN(ALIAS, (3, 4)) != 7) return 2;
    if (PLAIN(ENDS_IN_NAME, (5, 6)) != 111) return 3;
    if (THREE(ADD, , (7, 8)) != 15) return 4;
    if (VARIADIC(ADD, (9, 10)) != 19) return 5;
    if (KEEP(PLAIN(ADD, (1, PLAIN(ADD, (2, 3))))) != 6) return 6;
    if (TWICE(ADD, (1, 2)) != 9) return 7;
    if (PLAIN(fn, (9, 4)) != 5) return 8;
    return 0;
}
