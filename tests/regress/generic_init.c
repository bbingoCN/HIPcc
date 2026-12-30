// _Generic and __builtin_choose_expr that choose an address, and deeply nested typeof.
struct a { int x; }; struct b { int y; }; struct ops { int o; };
struct ops ao = { 1 }, bo = { 2 };
enum { A_ID = 3, B_ID = 4 };
struct ns { int type; long id; struct ops *ops, *alt; struct a *p; };
struct a av = { 1 };
#define OPS(o) (1 ? &o : (void *)0)
struct ns n1 = {
    .type = _Generic((&av), struct b *: 5, struct a *: 6), .id = _Generic((&av), struct b *: B_ID, struct a *: A_ID),
    .ops = _Generic((&av), struct b *: OPS(bo), struct a *: OPS(ao)), .alt = __builtin_choose_expr(sizeof(int) == 4, &bo, 0), .p = _Generic(1, default: &av) };
#define T(t) __typeof(__builtin_choose_expr((__builtin_types_compatible_p(typeof((t)0), typeof(0LL)) || __builtin_types_compatible_p(typeof((t)0), typeof(0ULL))), 0LL, 0L))
static long s2(T(int) a, T(int *) b) { return a + b; }
typeof(s2) *pp = s2;
extern typeof(s2) s2;
int main(void) {
    static struct ops *in = _Generic(av, struct a: &bo, default: &ao);
    if (n1.type != 6 || n1.id != 3 || n1.ops != &ao || n1.alt != &bo || n1.p != &av) return 1;
    if (pp(2, 3) != 5) return 2;
    return in == &bo ? 0 : 3;
}
