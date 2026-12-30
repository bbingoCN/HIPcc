// Variables with an alignment beyond that of the stack and of gcc's sections.
struct line { _Alignas(64) int a; char pad[70]; };
struct node { struct node *self; int v; };
typedef double wide __attribute__((aligned(32)));
static int off(const void *p, unsigned long a) { return (unsigned long)p % a != 0; }
static int bye;
int odd = 1; char global __attribute__((aligned(32))) = 1; static _Alignas(128) int zero; const _Alignas(64) char text[] = "text"; struct line lines[2];
static void leave(int *p) { bye += off(p, 128) ? 100 : *p; }
static int inner(int n) {
    int x __attribute__((aligned(64))) = 5, y = n; _Alignas(32) char m[3];
    m[0] = 1; m[2] = (char)n;
    if (off(&x, 64) || off(m, 32)) return -1;
    x += y; x++; ++x; x *= 2;
    int *p = &x; (*p)--;
    return x + m[0] + m[2] + (int)sizeof m;
}
int main(void) {
    for (int i = 0; i < 3; i++) if (inner(i) != 2 * (7 + i) + 3 + i) return 1; // (5 + i + 2) * 2 - 1 + 1 + i + 3
    struct line l = { 7, "abc" }, copy = l, *q = &copy;
    if (off(&l, 64) || off(&copy, 64) || q->a != 7 || copy.pad[2] != 'c' || copy.pad[3] || sizeof l != 128) return 2;
    _Alignas(256) struct node self = { &self, 3 };
    if (off(&self, 256) || self.self != &self || self.self->v != 3) return 3;
    _Alignas(64) int table[5] = { 1, 2, [4] = 9 };
    int sum = 0; for (unsigned i = 0; i < sizeof table / sizeof *table; i++) sum += table[i];
    if (off(table, 64) || sum != 12) return 4;
    wide w = 2.5; float __attribute__((aligned(32))) f = 1.5f; w *= f; if (off(&w, 32) || off(&f, 32) || w != 3.75) return 5;
    { __attribute__((cleanup(leave), aligned(128))) int c = 4; c++; }
    if (bye != 5) return 6;
    _Alignas(32) static int kept = 1; _Alignas(64) volatile int v = 3; v += kept;
    if (off(&global, 32) || off(&zero, 128) || off(text, 64) || off(lines, 64) || zero) return 7;
    return off(&kept, 32) || v != 4;
}
