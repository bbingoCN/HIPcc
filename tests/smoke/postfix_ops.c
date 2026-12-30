// More operators after ++ and --, a cast to a union (GNU C), and the sign of -0.0.
struct s { int v[3]; struct s *next; unsigned bits : 5; };
union u { const struct s *c; struct s *p; double d; };

static int take(int *p) { int r = p++[1]; return r * 10 + *p; }
static int put(int *p) { int *q = p; q++[1] = 7; return q - p; }
static int walk(struct s *s) { struct s *q = s; q++->bits++; q--->v[1] = 5; return (q == s) * 100 + s[0].bits * 10 + s[1].v[1]; }
static struct s *cast(const struct s *s) { return ((union u)s).p; }
static struct s *cast2(const struct s *s) { return ((__extension__(union { const struct s *a; struct s *b; })(s)).b)->next; }

int main(void) {
    int a[3] = {1, 2, 3};
    struct s s[2] = {{{1, 2, 3}, 0, 3}, {{4, 5, 6}, 0, 1}};
    _Bool b = 1;
    double zero = 0.0;
    float fzero = 0.0f;
    if (take(a) != 22) return 1;
    if (put(a) != 1 || a[1] != 7) return 2;
    if (walk(s) != 145) return 3;
    s[0].next = &s[1];
    if (cast(s) != s || cast2(s) != &s[1]) return 4;
    if (((union u)2.5).d != 2.5) return 5;
    b++;
    if (b != 1 || *(char *)&b != 1) return 6;
    if (1 / -zero > 0 || 1 / -fzero > 0) return 7;
    return 0;
}
