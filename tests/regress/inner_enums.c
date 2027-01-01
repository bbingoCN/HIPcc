// Structs with enums and named structs in them, read by many workers at the same time as others that only use names.
#define T(n) typedef struct { int v[n % 7 + 1]; } td##n; struct uses##n { td##n a; td##n *b; long c; };
#define S(n) struct has##n { enum tag##n { A##n = n, B##n, C##n = (A##n + 5) * 2 } e; struct in##n { td##n t; char c[B##n % 9 + 1]; } i; enum { D##n = C##n - n, E##n } f : 20; td##n z; int o[D##n % 5 + 1]; };
#define X(m, n) m(n##0) m(n##1) m(n##2) m(n##3) m(n##4) m(n##5) m(n##6) m(n##7) m(n##8) m(n##9)
#define Y(m, n) X(m, n##0) X(m, n##1) X(m, n##2) X(m, n##3) X(m, n##4) X(m, n##5) X(m, n##6) X(m, n##7) X(m, n##8) X(m, n##9)
Y(T, 1) Y(T, 2) Y(T, 3) Y(T, 4) Y(T, 5) Y(T, 6) Y(T, 7) Y(T, 8) Y(T, 9)
Y(S, 1) Y(S, 2) Y(S, 3) Y(S, 4) Y(S, 5) Y(S, 6) Y(S, 7) Y(S, 8) Y(S, 9)
#define P(n) bad += E##n != (n + 5) * 2 - n + 1 || sizeof(struct uses##n) != ((n % 7 + 1) * 4 + 7) / 8 * 8 + 16 || sizeof(((struct has##n *)0)->i) != ((n % 7 + 1) * 4 + (n + 1) % 9 + 1 + 3) / 4 * 4 || sizeof(struct in##n) != sizeof(((struct has##n *)0)->i);
// A tag of an inner struct that something before its struct and something after it uses
struct early { struct inside *p; } early;
struct outer { int a; struct inside { int x, y; union both { int i; float f; } u; } in; enum color { RED = 3, BLUE = RED << 2 } color; } outer = { 1, { 2, 3, { 4 } }, BLUE };
union both apart = { 5 };
struct late { struct inside in[2]; enum color c; int n[BLUE]; } late = { { { 1, 2, { 3 } }, { 4, 5, { 6 } } }, RED };
int size[sizeof(struct inside) == 12 ? 1 : -1];
typedef struct { enum { ONE = 1, TWO } k; struct named { short s; } n; } anon;
struct named of_anon = { TWO };
#define ROUND(x, a) (((x) + ((__typeof__(x))(a) - 1)) & ~((__typeof__(x))(a) - 1))
struct rounded { char a[ROUND(13, sizeof(long))]; struct deep { char b[ROUND(TWO + 1, 4)]; } d; };
int main(void) {
    int bad = 0;
    Y(P, 1) Y(P, 2) Y(P, 3) Y(P, 4) Y(P, 5) Y(P, 6) Y(P, 7) Y(P, 8) Y(P, 9)
    if (bad) return 1;
    early.p = &outer.in;
    if (early.p->y != 3 || outer.color != 12 || late.in[1].u.i != 6 || sizeof late.n != 48 || apart.i != 5 || late.c != RED) return 2;
    if (of_anon.s != 2 || sizeof(anon) != 8 || sizeof(struct rounded) != 20 || sizeof(struct deep) != 4) return 3;
    return 0;
}
