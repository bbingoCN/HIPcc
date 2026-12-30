// The operand of sizeof is a whole unary expression, with or without parentheses.
struct s { int a; char m[7]; struct s *next; double d; };
static struct s g, *gp = &g;
static char big[33];
int g1[sizeof (gp)->m], g2[sizeof gp->m], g3[sizeof *gp], g4[sizeof (gp)[0].d], g5[sizeof big], g6[sizeof -1], g7[sizeof &g], g8[sizeof (char) + 1], g9[sizeof gp->next->m + 1];
enum { E1 = sizeof (gp)->m, E2 = sizeof gp->next->next->a };
_Static_assert(sizeof (gp)->m == 7 && sizeof gp->m == 7 && sizeof (big) == 33 && sizeof big[0] == 1, "");
int f(struct s *p, int v) {
    char a[sizeof (p)->m], b[sizeof p->m], c[sizeof *p], d[sizeof (p)[0].d], e[sizeof v + 1];
    switch (v) { case sizeof (p)->m: return 1; case sizeof p->d: return 2; }
    if (sizeof a != 7 || sizeof b != 7 || sizeof c != 32 || sizeof d != 8 || sizeof e != 5) return 3;
    static int n = sizeof (p)->m * 2;
    if (!__builtin_constant_p(sizeof p->m) || !__builtin_constant_p(sizeof *p) || !__builtin_constant_p(sizeof v)) return 4;
    return n;
}
int main(void) {
    if (sizeof g1 != 28 || sizeof g2 != 28 || sizeof g3 != 128 || sizeof g4 != 32 || sizeof g5 != 132 || sizeof g6 != 16 || sizeof g7 != 32 || sizeof g8 != 8 || sizeof g9 != 32) return 5;
    if (E1 != 7 || E2 != 4) return 6;
    if (f(gp, 7) != 1 || f(gp, 8) != 2) return 7;
    if (f(gp, 1) != 14) return f(gp, 1);
    if (sizeof (gp)->m != 7 || sizeof gp->m != 7 || sizeof gp->next->m != 7) return 8;
    return 0;
}
