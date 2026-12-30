/* Qualifiers of what a pointer points to are part of its type; curl's typecheck-gcc.h and _Generic rely on it. */
#include <stdio.h>
#define TC(a, b) __builtin_types_compatible_p(__typeof__(a), b)
int main(void) {
    char *p = 0; const char *q = 0; const int ci = 1; int *const *pp = 0;
    printf("%d %d %d %d\n", TC(p, char *), TC(q, char *), TC(q, const char *), TC(ci, int));
    printf("%d %d\n", TC(pp, int **), TC(pp, int *const *));
    printf("%d %d\n", _Generic(q, char *: 1, const char *: 2), _Generic(p, const char *: 2, default: 3));
    return 0;
}
