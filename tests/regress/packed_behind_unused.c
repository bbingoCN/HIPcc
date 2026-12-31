// Data of unused variables is not kept. A packed variable can begin in the middle of 4 bytes that also have the end of an
// unused one: what it points to has to stay, and so has everything that is only used through it.
#define P __attribute__((packed))
struct P name { const char *s; int n; };
static const char unused_a[11] = "characters";
struct name first = { "abc", 5 };
static char unused_b[3] = "ab";
static struct name only_through_a_pointer = { "def", 6 };
static char unused_c = 1;
static struct P link { struct name *to; char c; } link = { &only_through_a_pointer, 'x' };
static char unused_d = 2;
struct P { struct link *l; } last = { &link };

int main(void) {
    if (!first.s || first.s[2] != 'c' || first.n != 5) return 1;
    if (last.l != &link || last.l->c != 'x') return 2;
    return last.l->to->s && last.l->to->s[1] == 'e' && last.l->to->n == 6 ? 0 : 3;
}
