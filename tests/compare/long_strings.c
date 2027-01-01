// Strings of so many pieces that others write their characters, in the places where a value can change afterwards.
#include <stdio.h>

#define P4(s)  s s s s
#define P16(s) P4(s) P4(s) P4(s) P4(s)
#define P128(s) P16(s) P16(s) P16(s) P16(s) P16(s) P16(s) P16(s) P16(s)

static const union { const unsigned char data[1025]; const double align; void *const ptr; } embedded = { P128("\037\213ab\x41\0" "\\n") };
static const char plain[] = P128("x" "" "yz\n");
struct two { char a[600]; int n; char b[4]; };
static struct two twice = { .a = P128("abc"), .n = 7, .a = "short", .b = "end" };
static struct two again = { .a = "short", .n = 8, .b = "abc", .a = P128("abcd") };
static char many[][600] = { [0 ... 2] = P128("abc"), "one", P128("de") };
static char exact[256] = P128("no");

static unsigned sum(const void *p, unsigned long n) {
    const unsigned char *c = p;
    unsigned h = 5381;
    while (n--) h = h * 33 + *c++;
    return h;
}

int main(void) {
    static const char inner[] = P128("in" "ner");
    printf("%u %zu %u\n", sum(&embedded, 1025), sizeof plain, sum(plain, sizeof plain));
    printf("%s %u %d %s\n", twice.a, sum(&twice, sizeof twice), twice.n, twice.b);
    printf("%zu %u %d %s\n", sizeof(struct two), sum(&again, sizeof again), again.n, again.b);
    printf("%zu %u %s\n", sizeof many, sum(many, sizeof many), many[3]);
    printf("%u %zu %u\n", sum(exact, sizeof exact), sizeof inner, sum(inner, sizeof inner));
    return 0;
}
