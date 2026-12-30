// Valid or accepted by gcc, but close to what is an error.
#include <stddef.h>
typedef int T;
struct s { char c; int a[0]; long l; };
struct later;
struct later *hold;
extern struct later one;
struct later { int x; } one = { 5 };
enum { SIX = 6, NEG = -3 };
_Static_assert(sizeof(struct s) == 16 && offsetof(struct s, l) == 8, "layout");
_Static_assert(SIX + NEG == 3, "enum"); ;;
_Static_assert(sizeof(char[SIX]) == 6 && _Alignof(long) == 8 && (T)-1 < 0 && 'a' == 97);
_Static_assert(__builtin_types_compatible_p(T, int) && !__builtin_types_compatible_p(T, long), "types");
static char exact[1 - 2 * !(sizeof(long) == 8)], none[0];

int unspecified();                                  // takes any arguments
int old_style(a, b, c) int a; char b; long *c; { return a + b + (c ? 1 : 0); }
int unspecified() { return 7; }
static int variadic(int n, ...) { return n; }
static void nothing(void) {}
static void pass_void(int a) { return a ? nothing() : (void)0; }
static int with_enum(enum later_enum *p) { return p == 0; }
static int empty_args(void (*f)(), int (*g)(void)) { f(1, 2); return g(); }
static int three(void) { return 3; }
static void two(int a, int b) { hold = a + b == 3 ? &one : 0; }

static int label_attributes(int x) {
    if (x > 2) goto big;
    if (x == 2) goto two;
    return 1;
big: __attribute__((__unused__))
    if (x > 5) x = 50;
    return x;
two: __attribute__((unused)); __attribute__((unused)) int y = 20;
    switch (x) { case 2: y++; __attribute__((fallthrough)); case 3: y++; }
    return y;
}

int main(void) {
    int x = 1, arr[3] = { 1, 2, 3 }, *p = arr;
    void *v = arr;
    if (old_style(1, 2) + old_style(1, 2, 0) < 6 || unspecified(1, 2, 3) != 7 || variadic(1, 2, 3.0) != 1) return 1;
    if ((char *)(v + 4) != (char *)(arr + 1) || sizeof(void) != 1 || sizeof(nothing) != 1) return 2;
    { int x = 2; { int x = 3; if (x != 3) return 3; } if (x != 2) return 3; }
    for (int x = 0; x < 1; x++) { int x = 9; if (x != 9) return 4; }
    (x) = 4; *(p) = 5; (arr)[1] = 6; *&x += 1; (*p)++; ++(p[1]); if (x != 5 || arr[0] != 6 || arr[1] != 7) return 5;
    pass_void(1); if (!with_enum(0) || empty_args(two, three) != 3 || hold != &one || one.x != 5) return 6;
    switch (x) { int unused; default: x = 1; break; case SIX ... 9: x = 2; }
    switch (x) { default: { switch (x) { default: x = 8; } } }
    extern int elsewhere(int); extern int elsewhere(int);
    if (x != 8 || sizeof exact != 1 || sizeof none || (x ? p : 0) != arr || (x ? v : p) != arr) return 7;
    ;;
    if (_Generic(x, int: 1, default: 2) != 1) return 8;
    if (label_attributes(1) != 1 || label_attributes(9) != 50 || label_attributes(3) != 3 || label_attributes(2) != 22) return 9;
    return sizeof(struct { int a : 3; int : 0; int b; }) != 8;
}
