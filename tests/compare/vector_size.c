/* __attribute__((vector_size(n))) is ignored. graphene_matrix_t (GTK) is 16 bytes instead of 64, so the library writes past it. */
#include <stdio.h>
typedef float m128 __attribute__((__vector_size__(16)));
typedef float v4 __attribute__((vector_size(16), __may_alias__));
typedef int v4i __attribute__((vector_size(16)));
typedef struct { m128 x, y, z, w; } mat;
struct s { char c; v4i v; };
void t1(void) { printf("%d %d %d %d", (int)sizeof(m128), (int)sizeof(v4), (int)sizeof(mat), (int)sizeof(struct s)); }
void t2(void) { v4i a = { 1, 2, 3, 4 }, b = { 5, 6, 7, 8 }; v4i c = a + b; printf("%d %d", c[0], c[3]); }
void t3(void) { m128 a = { 1, 2, 3, 4 }; float *f = (float *)&a; printf("%g %g", f[1], a[3]); }

int fork(void); int waitpid(int,int*,int); int fflush(FILE*); void _exit(int);
int main(void) { int st; setvbuf(stdout, 0, _IONBF, 0);
printf("t1: "); if (!fork()) { t1(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t2: "); if (!fork()) { t2(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
printf("t3: "); if (!fork()) { t3(); _exit(0); } waitpid(-1, &st, 0); if (st) printf(" CRASH"); puts("");
return 0; }
