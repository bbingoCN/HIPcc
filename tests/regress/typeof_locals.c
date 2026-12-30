// typeof and typedefs that name something of the function: in constant expressions and in the members of structs.
struct cmd { int pid; unsigned char u; long l[3]; };
#define is_signed_type(type) (((type)(-1)) < (type)1)
#define MAXS(type) (is_signed_type(type) + sizeof(type) * 2.41 + 1)
int f1(struct cmd *cmd) { char b[6 + (int)MAXS(typeof(cmd->pid)) + 7]; return sizeof b; }
int f2(struct cmd *cmd) { char b[is_signed_type(typeof(cmd->pid)) + 5]; return sizeof b; }
int f3(struct cmd *cmd) { char b[sizeof(typeof(cmd->pid))]; return sizeof b; }
int f4(struct cmd *cmd) { char b[(typeof(cmd->u))300]; return sizeof b; }
int f5(struct cmd *cmd) { static int b = (typeof(cmd->u))300; return b; }
int f6(struct cmd *cmd) { enum { A = (typeof(cmd->u))-1 }; return A; }
int f7(struct cmd *cmd, int x) { switch (x) { case (typeof(cmd->u))-1: return 7; case sizeof(cmd->l): return 8; } return 9; }
int f8(struct cmd *cmd) { _Static_assert((typeof(cmd->u))-1 == 255, ""); _Static_assert(__builtin_types_compatible_p(typeof(cmd->l[0]), long), ""); struct { int a : sizeof(typeof(cmd->u)) * 4; } s; s.a = -1; return s.a; }
int f9(struct cmd *cmd) { char b[__builtin_constant_p(is_signed_type(typeof(cmd->pid))) ? 3 : 4]; return sizeof b; }
int g1(int a) { union { typeof(a) v; char c[1]; } u = { .v = a + 1 }; return u.v; }
int g2(int a) { typedef short S; struct { S x, y; } u = { 1, 2 }; return sizeof u + a; }
int g3(int a) { enum { W = 5, N }; struct { unsigned x : W; char c[N]; } u; u.x = -1; return u.x + sizeof u.c + a; }
int g4(int a) { typedef int T; int (*p)(T) = g1; return p(a); }
int g5(long a) { struct { typeof(&a) p; } u = { &a }; return *u.p; }
int g6(int a) { struct { struct { typeof(a) z[2]; } i; } u = { { { 3, 4 } } }; return u.i.z[1] + a; }
int g7(char a) { typeof(typeof(a) *) p = &a; typeof(a + 1) q = 300; return sizeof *p + q; }
int g8(int a) { typedef struct { int m; } T; struct { T t; T *p; } u = { { 4 }, &u.t }; return u.p->m + a; }
// Integer constants with floating-point parts
int h7(void);
int h1[(int)(4 * 2.5 + 0.5)], h2[2.5 > 2 ? 3 : 4], h3[(int)2.9f + 1];
enum { H4 = (int)(10 * 0.75), H5 = !0.5 };
int h6(int x) { switch (x) { case (int)(1.5 * 4): return 1; } return 0; }
int h8(struct cmd *p) { return __builtin_constant_p(is_signed_type(typeof(p->pid))) + __builtin_constant_p((int)(-1)) + 2 * __builtin_constant_p((h7)()); }
int h7(void) { return __builtin_constant_p(2.5) + __builtin_constant_p((int)(2.5 * 2)); }
int main(void) {
    struct cmd c;
    if (f1(&c) != 24) return 1;
    if (f2(&c) != 6) return 2;
    if (f3(&c) != 4) return 3;
    if (f4(&c) != 44) return 4;
    if (f5(&c) != 44) return 5;
    if (f6(&c) != 255) return 6;
    if (f7(&c, 255) != 7) return 7;
    if (f7(&c, 24) != 8) return 8;
    if (f7(&c, 1) != 9) return 9;
    if (f8(&c) != -1) return 10;
    if (f9(&c) != 3) return 11;
    if (g1(1) != 2) return 12;
    if (g2(1) != 5) return 13;
    if (g3(1) != 38) return 14;
    if (g4(1) != 2) return 15;
    if (g5(9) != 9) return 16;
    if (g6(1) != 5) return 17;
    if (g7(1) != 301) return 18;
    if (g8(1) != 5) return 19;
    if (sizeof h1 / 4 != 10) return 20;
    if (sizeof h2 / 4 != 3) return 21;
    if (sizeof h3 / 4 != 3) return 22;
    if (H4 != 7) return 23;
    if (H5 != 0) return 24;
    if (h6(6) != 1) return 25;
    if (h7() != 2) return 26;
    if (h8(&c) != 2) return 27;
    return 0;
}
