/* { 0 } for an automatic struct whose first member is a struct, or for an array of structs: the 0 is taken for the address
   of a struct to copy. Brace elision, but in its most common form; { } and static ones work. */
#include <stdio.h>
#include <string.h>
typedef struct { void *p; int a; double d; long l; } S;
typedef struct { double x, y; } P;
typedef struct { P b, c; double w; int f[3]; } E;
typedef struct { S s; P p; } N;
static void show(S *s, int n) { for (int i = 0; i < n; i++) printf("%d %d %g %ld;", s[i].p != 0, s[i].a, s[i].d, s[i].l); }
void t1(void) { S s[3] = { 0 }; show(s, 3); }
void t2(void) { S s[3] = { { 0 } }; show(s, 3); }
void t3(void) { S s[2] = { }; show(s, 2); }
void t4(void) { E e; memset(&e, 1, sizeof e); e.b = (P) { .x = 12.0, .y = -4.0 }; e.c = (P) { .y = 3 }; printf("%g %g %g %g", e.b.x, e.b.y, e.c.x, e.c.y); }
void t5a(void) { N n = { 0 }; show(&n.s, 1); }
void t5b(void) { N m = { .p = { 1, 2 } }; printf("%g", m.p.y); show(&m.s, 1); }
static P c6(int k) { return (P) { k ? 1 : 2, k > 1 ? 3 : 4 }; }
void t6(void) { P p = c6(1); printf("%g %g", p.x, p.y); }
static void c7(P *p) { *p = (P) { 7, 8 }; }
void t7(void) { P p; c7(&p); printf("%g %g", p.x, p.y); }
void t8(void) { E e[2] = { 0 }; E f = e[1]; printf("%g %d", f.w, f.f[2]); }
void t9(void) { const P a[] = { { 1, 2 }, { 3, 4 } }; P b = a[1]; printf("%g", b.x); }
void t10(void) { static S s[3] = { 0 }; show(s, 3); }
void t11(void) { P p[2] = { 0 }; printf("%g", p[1].y); }
void t12(void) { struct { int a; struct { int b, c; } d; } q = { 0 }; printf("%d", q.d.c); }
void t13(void) { struct { S s; } q = { 0 }; show(&q.s, 1); }
void t14(void) { struct { P p; } q = { 0 }; printf("%g", q.p.y); }
void t15(void) { S s = { NULL }; show(&s, 1); }
void t16(void) { S *s = (S[2]) { 0 }; show(s, 2); }
void t17(void) { N n = { NULL }; show(&n.s, 1); }

int fork(void); int waitpid(int,int*,int); int fflush(FILE*); void _exit(int);
int main(void) { int st; setvbuf(stdout, 0, _IONBF, 0);
printf("t1: "); if (!fork()) { t1(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t2: "); if (!fork()) { t2(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t3: "); if (!fork()) { t3(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t4: "); if (!fork()) { t4(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t5a: "); if (!fork()) { t5a(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t5b: "); if (!fork()) { t5b(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t6: "); if (!fork()) { t6(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t7: "); if (!fork()) { t7(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t8: "); if (!fork()) { t8(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t9: "); if (!fork()) { t9(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t10: "); if (!fork()) { t10(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t11: "); if (!fork()) { t11(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t12: "); if (!fork()) { t12(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t13: "); if (!fork()) { t13(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t14: "); if (!fork()) { t14(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t15: "); if (!fork()) { t15(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t16: "); if (!fork()) { t16(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t17: "); if (!fork()) { t17(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
return 0; }
