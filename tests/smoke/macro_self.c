// A macro's own name in its expansion stays as it is, also after it has gone through other macros.
#include <string.h>
struct state { int needed; int (*low)(int); } st;
static int twice(int x) { return 2 * x; }
#define cur (&st)
#define needed (cur->needed)
#define low cur->low
#define ID(x) x
#define ID2(x) ID(x)
#define SUM(a, b) (a + b)
#define CHECK(e) ((void)(!(e) ? fail(__LINE__) : 0))
#define STR(...) STR_(__VA_ARGS__)
#define STR_(...) #__VA_ARGS__
#define JOIN(a, b) a##b
#define A x + A
#define foo(x) [foo(x)]
#define loop loop
#if ID(loop) || ID2(loop)
#error a name without a value counts as 0
#endif
static int failed;
static int fail(int line) { return failed = line; }

static int test(void) {
    CHECK(needed == 5);
    CHECK(ID(needed) == 5);
    CHECK(ID2(ID2(needed)) == 5);
    CHECK(SUM(needed, low(needed)) == 15);
    CHECK(ID(low)(low(low(3))) == 24);
    CHECK(strcmp(STR(A), "x + A") == 0);
    CHECK(strcmp(STR(ID2(ID2(A))), "x + A") == 0);
    CHECK(strcmp(STR(foo(foo(A))), "[foo([foo(x + A)])]") == 0);
    CHECK(strcmp(STR(ID(foo)(1)), "[foo(1)]") == 0);
    CHECK(strcmp(STR(JOIN(lo, op) JOIN(A, B)), "loop AB") == 0);
    return failed;
}
#undef needed
#undef low

int main(void) {
    st.needed = 5;
    st.low = twice;
    return test();
}
