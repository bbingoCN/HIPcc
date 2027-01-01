// Values of more than 1,500 tokens, whose members and elements are computed by different workers. gcc says what they have to be.
#include <stdio.h>
#include <string.h>
#define F4(x) ((((x) * 7 + 3) ^ ((x) << 2)) - (((x) >> 1) | ((x) & 5)))
#define F3(x) (F4(x) + F4((x) + 1) * F4((x) ^ 9))
#define F2(x) (F3(x) - (F3((x) + 2) ? F3((x) * 3) : F3(1)))
#define F1(x) (F2(x) + F2((x) + 4))
struct small { int a; char b[6]; };
struct inner { long l; struct small s[3]; const char *name; unsigned short u; };
static int target[10];
static int twice(int x) { return 2 * x; }

// Any order, `[a ... b] =`, and elements without an index behind both
static const int order[40] = { [30] = F1(1), F1(2), [3] = F1(3), F1(4), [10 ... 14] = F1(5), F1(6), [20] = F1(7), [0] = F1(8) };
static const unsigned char bytes[300] = { [7 ... 200] = (unsigned char)F1(9), (unsigned char)F1(10), [250 ... 255] = 3, [1] = (unsigned char)F1(11) };
static const double wide[5 * 4] = { [1 + 1] = F1(12), [sizeof(int) * 2 ... 11] = F1(13) / 3.0, [0] = -0.5 };
// The last value of an element counts
static int again[6] = { F1(1), [2] = F1(2), [0] = F1(3), F1(4), [1 ... 2] = F1(5), [2] = 77 };
static struct small same[2] = { [0].a = F1(1), [1] = { F1(2), "xyz" }, [0].b = "ab", [0].a = 5 };
// Structs in structs, by name and by position
static const struct inner nested[] = {
    [2] = { .u = (unsigned short)F1(3), .name = "two" "2", .s = { [1] = { F1(4), { 1, 2, [4] = (char)F1(5) } }, { .b = "abcde" } }, .l = F1(6) },
    [0] = { F1(7), { { F1(8), "q" }, { 1, "" } }, "zero", 9 },
    { .l = (long)&((struct inner *)0)->u + F1(9), .s[2].a = F1(10), .s[0] = { 4, "s" } },
};
static const struct { struct inner in; int (*call)(int); int *p; struct { int x, y; }; struct inner last[2]; } whole = {
    .last = { [1] = { .l = F1(1), .name = "last" } }, .p = &target[F1(2) * 0 + 4], .call = twice, .in = { .l = F1(3), .s = { { F1(4) } } }, .y = F1(5), .x = 6 };
// Members that share bytes, and a union
static struct { unsigned a : 3, b : 7; int c; unsigned : 4; unsigned d : 9; } bits = { .c = F1(1), .d = F1(2) & 511, .a = F1(3) & 7, .b = F1(4) & 127 };
static const struct { int kind; union { long l; char c[8]; struct small s; } u; } tagged[] = { { 1, { .s = { F1(5), "u" } } }, { 2, { F1(6) } }, { .u.c = "c", .kind = F1(7) } };
static const struct { int i; union { int x; char c; }; int j; } in_order = { F1(1), { F1(2) }, F1(3) };
// No braces of their own
static const struct small flat[3] = { F1(1), 'a', 'b', 'c', 'd', 'e', 'f', F1(2), "gh", F1(3) };
static const int grid[3][4] = { F1(1), F1(2), F1(3), F1(4), F1(5), F1(6), [2] = { [1] = F1(7), F1(8) } };
static const char *const names[] = { [4] = "four", [1 ... 2] = (const char *)0 + (F1(3) ? 0 : 1), [3] = "three" + 1, [0] = F1(2) ? "zero" : "none" };

static void show(const char *name, const void *p, size_t n) {
    unsigned long h = 5381;
    for (size_t i = 0; i < n; i++) h = h * 33 + ((const unsigned char *)p)[i];
    printf("%s %zu %lx\n", name, n, h);
}
#define SHOW(x) show(#x, &x, sizeof x)
int main(void) {
    static int local[9] = { [8] = F1(20), [2 ... 4] = F1(21), [0] = F1(22), [6] = F1(23) };
    SHOW(order); SHOW(bytes); SHOW(wide); SHOW(again); SHOW(same); SHOW(bits); SHOW(flat); SHOW(grid); SHOW(local); SHOW(in_order);
    for (int i = 0; i < 3; i++) {
        SHOW(nested[i].l); SHOW(nested[i].s); printf("%s %d\n", nested[i].name ? nested[i].name : "-", nested[i].u);
        printf("%d\n", tagged[i].kind); SHOW(tagged[i].u.c[0]);
    }
    printf("%d %d %d %d %ld %s\n", whole.call(4), (int)(whole.p - target), whole.x, whole.y, whole.last[1].l, whole.last[1].name);
    SHOW(whole.in.s); SHOW(whole.last[0]);
    for (int i = 0; i < 5; i++) printf("%s\n", names[i] ? names[i] : "-");
    return 0;
}
