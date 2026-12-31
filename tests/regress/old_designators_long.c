// GNU `field: value` in a value so long that other workers write it, and old-style parameters in front of variables.
struct s { int n, a[40]; const char *name; int last; };
#define TEN(x) x, x, x, x, x, x, x, x, x, x
static struct s g = { a: { TEN(1), TEN(2), TEN(3), TEN(4) }, n: 7, last: 9, name: "abc" };

int f(a, b, c) int a; long b; char c; { return a + (int)b * c; }
int after = 5;
static int (*const table[])() = { f };

int main(void) {
    int sum = 0;
    for (int i = 0; i < 40; i++) sum += g.a[i];
    if (sum != 100) return 1;
    if (g.n != 7 || g.last != 9 || g.name[2] != 'c' || g.name[3]) return 2;
    if (f(1, 2L, 3) != 7 || after != 5) return 3;
    return table[0](1, 1L, 1) == 2 ? 0 : 4;
}
