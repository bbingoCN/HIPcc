// Every way to name a type, in the places where the fast paths for declarations meet each other.
#include <stdio.h>

typedef enum { RED, GREEN = 5, BLUE } Color;
typedef enum shade { DARK = -1, LIGHT = GREEN + 2 } Shade;
typedef enum { WIDE = 0x1ffffffffLL } Wide;
typedef enum { BIT0 = 1 << 0, BIT4 = 1 << 4, BOTH = BIT0 | BIT4 } __attribute__((packed)) Flags;
typedef enum {
    N00, N01, N02, N03, N04, N05, N06, N07, N08, N09, N10, N11, N12, N13, N14, N15, N16, N17, N18, N19,
    N20, N21, N22, N23, N24, N25, N26, N27, N28, N29, N30, N31, N32, N33, N34, N35, N36, N37, N38, N39,
    N40, N41, N42, N43, N44, N45, N46, N47, N48, N49, N50, N51, N52, N53, N54, N55, N56, N57, N58, N59,
    N60, N61, N62, N63, N64, N65, N66, N67, N68, N69 = 100, N70
} Many;

typedef int Old __attribute__((deprecated));
typedef unsigned long Word __attribute__((__unused__));
typedef int Aligned __attribute__((aligned(16)));
typedef int Byte __attribute__((mode(QI)));

typedef int Binary(int, int);
typedef Color Next(Color c);
typedef const char *Name(const Shade *, ...);
typedef void Nothing(void);
typedef enum shade (Named)(int);
typedef Color (Bracketed)(Color c);
typedef Color (JustColor);

typedef int Same;
typedef int Same;
typedef Same Again;
typedef Same Again;

struct holder { Color color; Flags flags; Binary *op; Next *next; Many many; Wide wide; };

static Binary add;
static int add(int a, int b) { return a + b; }
static Next next;
static Color next(Color c) { return c == RED ? GREEN : BLUE; }
static const char *name(const Shade *s, ...) { return *s == DARK ? "dark" : "light"; }
static Name *const namer = name;
static int count;
static void bump(void) { count++; }

static int apply(Binary op, int a, int b) { return op(a, b); }

static enum shade light(int n) { return n ? LIGHT : DARK; }
static Named *const named = light;
static Bracketed *const bracketed = next;

int main(void) {
    struct holder h = {BLUE, BOTH, add, next, N70, WIDE};
    Shade s = DARK;
    Nothing *f = bump;
    Again again = 3;
    f();
    {
        typedef enum { INNER = 42 } Color;
        Color c = INNER;
        printf("%d %zu\n", c, sizeof(Color));
    }
    printf("%d %d %d %d %d\n", RED, GREEN, BLUE, DARK, LIGHT);
    printf("%d %d %d %lld\n", h.color, h.flags, h.many, (long long)h.wide);
    printf("%zu %zu %zu %zu\n", sizeof(Color), sizeof(Flags), sizeof(Wide), sizeof(Many));
    printf("%zu %zu %zu %zu\n", sizeof(Old), sizeof(Word), _Alignof(Aligned), sizeof(Byte));
    printf("%d %d %s %d %d\n", apply(h.op, 2, 3), h.next(RED), namer(&s), count, again);
    printf("%d %d %zu\n", named(1), bracketed(GREEN), sizeof(JustColor));
    return 0;
}
