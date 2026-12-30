/* long double is kept as a double, so libraries that are given one (printf, strtold) read garbage. */
#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
static void show(int n, ...) { va_list a; va_start(a, n); while (n--) printf("%Lg ", va_arg(a, long double)); va_end(a); }
static void mix(int n, ...) { va_list a; va_start(a, n); int i = va_arg(a, int); long double l = va_arg(a, long double); double d = va_arg(a, double); int j = va_arg(a, int); va_end(a); printf("%d %Lg %g %d", i, l, d, j); }
void t1(void) { printf("%Lf", 1.5L); }
void t2(void) { long double l = 1.23456789012345678L; printf("%.17Lf", l); }
void t3(void) { show(2, 1.5L, 2.5L); }
void t4(void) { mix(4, 1, 2.5L, 3.5, 4); }
void t5(void) { char b[64]; snprintf(b, sizeof b, "%.3Le", 1.5L); printf("%s", b); }
struct c { const char *f; long double v; int w; };
void t6(void) { static const struct c t[] = { { "%Lf", 1.5L, 1 }, { "%Lg", 2.25L, 2 } }; for (int i = 0; i < 2; i++) { printf(t[i].f, t[i].v); printf(" %d ", t[i].w); } }
void t7(void) { struct c t[] = { { "%Lf", 1.5L, 1 }, { "%Lg", 2.25L, 2 } }; for (int i = 0; i < 2; i++) { printf(t[i].f, t[i].v); printf(" %d ", t[i].w); } }
void t8(void) { static const long double a[] = { 1.5L, -2.0L, 1e300L }; printf("%Lg %Lg %Lg", a[0], a[1], a[2]); }
void t9(void) { double d = 1.5; printf("%Lf %d", (long double)d, 7); }
void t10(void) { static long double g = 3.25L; g += 1; printf("%Lf", g); }
void t11(void) { static const struct { long double v; } t = { 1.23456789012345678901L }; printf("%.17Lf", t.v); }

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
return 0; }
