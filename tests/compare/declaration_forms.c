// Declarations outside of functions in all the forms that are read by many workers at the same time, in any order. gcc says what they mean.
#include <stdio.h>
#include <stddef.h>
typedef __signed__ __int128 s128 __attribute__((aligned(16))); typedef unsigned int wide __attribute__((aligned(64))); typedef char lines[3] __attribute__((__aligned__(8 << 2)));
typedef void handler(int); typedef handler *handler_p; typedef int (compare)(const void *a, const void *b); typedef handler_p (*chooser)(int sig, handler_p old);
typedef wide wider; typedef s128 pair_of[2];
struct with { char c; wide w; lines l; wider x; }; struct plain { char c; s128 s; handler_p h; chooser pick; compare *by; };
// The same again and again, and a definition after them or none
extern int again; extern struct later thing; extern int again; extern int (*callback)(int); extern struct later thing; extern int (*callback)(int); extern int again;
extern int sized[]; extern int sized[4]; extern int missing; extern int missing; extern void (*unused_hook)(struct later *, int alias, void (*cleanup)(int destructor));
struct later { int a, b; } thing = { 1, 2 };
static int twice(int x) { return 2 * x; }
int again = 7, (*callback)(int) = twice, sized[] = { 1, 2, 3, 4 };
enum { N = 5, M = sizeof(long) * N, P = (__typeof__(N))(M) + 1, LAST = ((__typeof__(3UL))7 - 1) & ~1 };
extern const unsigned long bits[((N * 13) + ((sizeof(long) * 8)) - 1) / ((sizeof(long) * 8))][(1 << 2) + (4*0)]; extern char text[(16)] __attribute__((__section__(".mine")));
const unsigned long bits[2][4] = { { 1, 2 }, { [3] = N } }; char text[16] = "in a section";
// A `[]` whose elements have to be counted
static const char *const names[] = { "a", "b" "c", (const char *)0, "d", }; static struct later list[] = { { 1, 2 }, { 3 }, { .b = 4 } }; static unsigned char few[] = { 1, 2, (1 && 3) ? 4 : 5 };
static struct later flat[] = { 1, 2, 3, 4, 5 }; static char braces[] = { "text" }, one[] = "one"; static int places[] = { [3] = 1, 2, [0] = 9 }; static int (*calls[])(int) = { twice, &twice, 0 };
static double numbers[] = { 1, 2.5, N }; static struct { struct later l; int z; } nested[] = { { { 1, 2 }, 3 }, { { 4 }, 5 } }; static union { int i; float f; } either[] = { { 1 }, { .f = 2 } };
// Functions in sections, declared before or not
static inline int __attribute__((__section__(".text.warm"))) __attribute__((__cold__)) in_warm(int x) { return x + N; }
static int __attribute__((section(".text.cold"))) in_cold(void); int not_cold(void) { return in_cold() + 1; }
static int __attribute__((section(".text.cold"))) in_cold(void) { return in_warm(1); } __attribute__((section(".text.warm"), noinline)) int global_warm(int alias, int (*cleanup)(int mode)) { return cleanup(alias); }
_Static_assert(sizeof(struct with) == 192, "the sizes of types that come later"); _Static_assert(M == 40 && P == 41, "constants"); _Static_assert(1);
int main(void) {
    printf("%zu %zu %zu %zu %zu\n", sizeof(struct with), sizeof(struct plain), offsetof(struct with, l), offsetof(struct plain, pick), sizeof(pair_of));
    printf("%zu %zu %zu %zu\n", _Alignof(wide), _Alignof(s128), _Alignof(lines), sizeof(wide));
    printf("%d %d %d %d %d %zu %s\n", again, callback(4), thing.b, sized[3], LAST, sizeof sized, text);
    printf("%zu %lu %zu\n", sizeof bits, bits[1][3], sizeof text);
    printf("%zu %zu %zu %zu %zu %zu %zu %zu %zu %zu %zu\n", sizeof names, sizeof list, sizeof few, sizeof flat, sizeof braces, sizeof one, sizeof places, sizeof calls, sizeof numbers, sizeof nested, sizeof either);
    printf("%s %d %d %d %d %s %d %d %g %d %d\n", names[3], list[2].b, few[2], flat[2].a, flat[1].b, braces, places[4], calls[1](5), numbers[2], nested[1].z, either[0].i);
    printf("%d %d %d\n", not_cold(), in_warm(3), global_warm(4, twice));
    typedef int inside __attribute__((aligned(32))); struct local { char c; inside x; }; inside v = 3; static inside kept = 4;
    printf("%zu %zu %zu %d %d %d\n", sizeof(inside), _Alignof(inside), sizeof(struct local), (int)((unsigned long)&v % 32), (int)((unsigned long)&kept % 32), v + kept);
    return 0;
}
