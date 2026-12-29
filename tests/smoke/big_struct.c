/* A struct with 1111 members and one nested in it, and members after ones with parentheses. */
#define X10(m, p) m(p##0) m(p##1) m(p##2) m(p##3) m(p##4) m(p##5) m(p##6) m(p##7) m(p##8) m(p##9)
#define X100(m, p) X10(m, p##0) X10(m, p##1) X10(m, p##2) X10(m, p##3) X10(m, p##4) X10(m, p##5) X10(m, p##6) X10(m, p##7) X10(m, p##8) X10(m, p##9)
#define X1000(m, p) X100(m, p##0) X100(m, p##1) X100(m, p##2) X100(m, p##3) X100(m, p##4) X100(m, p##5) X100(m, p##6) X100(m, p##7) X100(m, p##8) X100(m, p##9)
#define MEMBER(n) int n;
struct Big { X1000(MEMBER, a) struct { X100(MEMBER, b) } inner; X10(MEMBER, c) char last; };
static struct Big s = { .a999 = 4, .inner = { .b99 = 5 }, .c9 = 6, .last = 7 };
struct Ops { int kind; const char *name; int (*gate)(void); int (*run)(int, char); int after[2], last; };
static int run(int a, char b) { return a + b; }
static struct Ops ops = { 1, "x", 0, run, { 2, 3 }, 4 };
int main(void) {
    if (sizeof ops != 48 || ops.run(40, 2) != 42 || ops.after[1] != 3 || ops.last != 4) return 3;
    if (sizeof s != 1111 * 4) return 1;
    if (__builtin_offsetof(struct Big, a999) != 3996 || __builtin_offsetof(struct Big, last) != 4440) return 2;
    return !(s.a999 == 4 && s.inner.b99 == 5 && s.c9 == 6 && s.last == 7 && s.a500 == 0);
}
