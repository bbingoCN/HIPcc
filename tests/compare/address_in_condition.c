/* int n = 0; if (f(&n) && n > 0): the condition is folded with n as 0 before f(&n) is looked at. */
#include <stdio.h>
static int c; static int f(int *n) { c++; if (n) *n = 3; return 1; }
void t1(void) { int n = 0; if (f(&n) && n > 0) printf("yes "); printf("calls %d n %d", c, n); }
void t2(void) { if (f(0) && 0) printf("yes "); printf("calls %d", c); }
void t3(void) { const int z = 0; if (f(0) && z) printf("yes "); printf("calls %d", c); }
void t4(void) { if (f(0) || 1) printf("yes "); printf("calls %d", c); }
void t5(void) { int n = 0; if (!f(&n) || n <= 0) printf("skip "); printf("calls %d n %d", c, n); }
void t6(void) { int n = 0; int r = f(&n) && n > 0; printf("%d calls %d", r, c); }
void t7(void) { int n = 0; while (f(&n) && n > 0) { printf("w "); break; } printf("calls %d", c); }
void t8(void) { int n = 0; if ((n = 5) && n > 3) printf("yes"); }
void t9(void) { int n = 1; if (n-- && n == 0) printf("yes"); }
void t10(void) { int n = 0; if (c == 0 && (n = 4) && n == 4) printf("yes"); }
void t11(void) { int n = 0, *p = &n; if (f(p) && n > 0) printf("yes"); }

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
