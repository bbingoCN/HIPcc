/* Constant floating-point arithmetic in static data: only the first number is kept, and the rest of an array is 0. */
#include <stdio.h>
#define PI 3.1415926535897932384626433832795028841971693993751
#define MAX(a, b) (((a) > (b)) ? (a) : (b))
typedef struct { int x, y, width, height; } C; typedef struct { double xx, yx, xy, yy, x0, y0; } M;
typedef struct { M a, b; double x, y, width, height; int r, fh, fv, sw, sh; } Pl;
static C get(const int *p) { C c = { p[0], p[1], p[2], p[3] }; return c; }
static void tr(M *m, double x, double y) { M t = { 1, 0, 0, 1, x, y }; *m = t; }
void t1(void) { static const double r[4] = { 0.0, -PI / 2.0, PI, PI / 2.0 }; for (int i = 0; i < 4; i++) printf("%g ", r[i]); }
void t2(void) { static const double r[] = { PI / 2.0 }; printf("%g ", r[0]); }
void t3(void) { static const double r[] = { -PI }; printf("%g ", r[0]); }
void t4(void) { static double r = -PI / 2; printf("%g ", r); }
void t5(void) { static const double r[] = { -1.5 / 2.0, 1.0 / 3, (1.0 + 2) * 2, 7 / 2, 7 / 2.0 }; for (int i = 0; i < 5; i++) printf("%g ", r[i]); }
void t6(void) { double r[] = { -PI / 2.0, PI / 2.0 }; printf("%g %g", r[0], r[1]); }
static const double g[4] = { 0.0, -PI / 2.0, PI, PI / 2.0 };
void t7(void) { for (int i = 0; i < 4; i++) printf("%g ", g[i]); }
void t8(void) { static const float r[] = { -1.5f / 2, 1 / 4.0f }; printf("%g %g", r[0], r[1]); }
void t9(void) { int v[] = { 1, 2, 3, 4 }; C p = get(v); M m; tr(&m, -(p.x + p.width / 2.0), -(p.y + p.height / 2.0)); printf("%g %g", m.x0, m.y0); }
static double mk(const int *st, C part, double w) { Pl p = { .width = MAX(w, 0.0), .r = st[1] }; const int s = p.r % 2 == 1; const double tw = MAX(s ? part.height : part.width, 1); return MAX(p.width / tw, 0.0001); }
void t10(void) { int v[] = { 1, 2, 3, 4 }; printf("%g", mk(v, get(v), 12.0)); }
void t11(void) { int s = 1; C p = { 1, 2, 3, 4 }; const double tw = MAX(s ? p.height : p.width, 1); printf("%g", tw); }
void t12(void) { int s = 0, a = 7; double d = MAX(a, 1); double e = MAX(a / 2.0, 1); double f = s ? a : 1.5; double g = s ? 1.5 : a; printf("%g %g %g %g", d, e, f, g); }
static void sc(M *m, double x, double y) { tr(m, x, y); }
void t13(void) { M m; double w = 3; const double t = 4; sc(&m, MAX(w / t, 0.0001), MAX(w / t, 5)); printf("%g %g", m.x0, m.y0); }

int fork(void); int waitpid(int,int*,int); int fflush(FILE*); void _exit(int);
int main(void) { int st; setvbuf(stdout, 0, _IONBF, 0);
printf("t1: "); if (!fork()) { t1(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t2: "); if (!fork()) { t2(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t3: "); if (!fork()) { t3(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t4: "); if (!fork()) { t4(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t5: "); if (!fork()) { t5(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t6: "); if (!fork()) { t6(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t7: "); if (!fork()) { t7(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t8: "); if (!fork()) { t8(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t9: "); if (!fork()) { t9(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t10: "); if (!fork()) { t10(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t11: "); if (!fork()) { t11(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t12: "); if (!fork()) { t12(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t13: "); if (!fork()) { t13(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
return 0; }
