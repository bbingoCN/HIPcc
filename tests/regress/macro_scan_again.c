// The result of a macro is scanned again, together with what its arguments have become. A macro that only passes an
// argument through can complete a call that way, also in a long argument.
#define ADD(a, b) ((a) + (b))
#define ARGS (1, 2)
#define ALIAS ADD
#define EVAL(x) x
#define VARIADIC(...) __VA_ARGS__
#define PAREN(x) (x)
#define SUM(x) 100 + x + 1000
#define TWO(x, y) 10 * x + 100 * y
#define LONG(x) (0 ? sizeof(#x) : (x))
#define FIFTY 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 0 + 50
static int NUM(int x) { return x; }
#define NUM(x) (NUM(x) + 1)
int main(void) {
    if (EVAL(ADD ARGS) != 3) return 1;
    if (VARIADIC(ADD ARGS) != 3) return 2;
    if (PAREN(ADD ARGS) != 3) return 3;
    if (EVAL(EVAL(ALIAS ARGS)) != 3) return 4;
    if (SUM(ADD ARGS) != 1103) return 5;
    if (TWO(ADD ARGS, ALIAS ARGS) != 330) return 6;
    if (LONG((FIFTY + FIFTY + FIFTY + ADD ARGS + FIFTY)) != 203) return 7;
    if (EVAL(NUM(4)) != 5 || SUM(NUM(4)) != 1105) return 8; // a name inside its own expansion stays as it is
    int first = __COUNTER__, second = EVAL(__COUNTER__ + 0 * ADD ARGS), third = __COUNTER__;
    if (second != first + 1 || third != first + 2) return 9;
    if (SUM(ADD
            ARGS) != 1103) return 10;
    if (EVAL(ADD
             ARGS) != 3) return 11;
    return 0;
}
