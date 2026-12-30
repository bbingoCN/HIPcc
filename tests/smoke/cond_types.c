// The type of `c ? a : b` depends on both sides, also when only one of them is ever used.
struct s { short code; int v[3]; struct s *next; };
union u { const struct s *a; struct s *b; };
#define NULLP ((void *)0)

static int f1(int c, struct s *p) { return (c ? NULLP : p)->v[1]; }
static int f2(int c, struct s *p) { return (c ? p->next : NULLP)->v[1]; }
static int f3(int c, struct s *p) { return (c ? 0 : (p + 1))->code; }
static struct s *f4(int c, struct s *p) { return &(c ? (void *)0 : p)[1]; }
static int f5(int c, struct s *p) { return (((c) ? NULLP : (p->next)) == p) + (int)((c ? ((void *)(0)) : p) + 1 == p + 1); }
static int f6(int c, void *q, int *p) { return (c ? q : p) == p; }
static struct s *f7(const struct s *p) { return ((__extension__ (union u)(p)).b)->next; }
static int f8(struct s *p) { return (1 ? NULLP : p) == 0 && (0 ? NULLP : p)->v[2] == 3; }

int main(void) {
    struct s a[2] = {{7, {1, 2, 3}, 0}, {8, {4, 5, 6}, 0}};
    int one = 1, x = 3;
    a[0].next = &a[1];
    if (f1(0, a) != 2 || f2(1, a) != 5 || f3(0, a) != 8 || f4(0, a) != &a[1]) return 1;
    if (f5(0, a) != 1 || !f6(1, &x, &x) || f7(a) != &a[1] || !f8(a)) return 2;
    if ((0 ? 1ul : -1) < 0 || (1 ? -1 : 1u) < 0 || (one ? -1 : 1u) < 0) return 3;
    if ((1 ? 1 : 2.0) / 2 != 0.5 || (one ? 1 : 2.0) / 2 != 0.5 || (0 ? 2.0f : 1) / 2 != 0.5) return 4;
    if (sizeof(1 ? (char)1 : 2) != sizeof(int) || sizeof(one ? 1 : 2l) != sizeof(long)) return 5;
    if ((1 ? (unsigned char)200 : 0) << 24 > 0) return 6;
    if ((x == 9 ? 1 ? 10 : 20 : 30) != 30 || (x == 3 ? 1 ? 10 : 20 : 30) != 10 || (1 ? x ? 4 : 5 : 6) != 4) return 7;
    switch (x) { case 1 ? 3 : 4: return 0; }
    return 8;
}
