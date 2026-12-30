// A parameter or local variable hides a typedef or an enumerator of the same name.
typedef struct list { int base, n; } *list;
typedef int size;
enum { COUNT = 5, MODE };

static int *f1(list list) { return (list) ? &(list)->n : 0; }
static int f2(list list, int size) { (list)->n = (size) + 1; return (list)->base * (size) - (size); }
static int f3(int COUNT) { int r = 0; if (COUNT) r = 1; if (COUNT == 5) r += 2; if ((COUNT) - 5 == 0) r += 4; return r; }
static int f4(int MODE) { int COUNT = MODE + 1; { enum { COUNT = 9 }; MODE += COUNT; } return MODE * 100 + COUNT; }
static int f5(void) { size size = sizeof(size) + 1; { typedef char size; return sizeof(size) * 10 + (size)258; } }
static int f6(int x) { int size[3] = {1, 2, 3}; return (size)[x] + *(size + 1); }

int main(void) {
    struct list l = {3, 4};
    if (f1(&l) != &l.n || f1(0)) return 1;
    if (f2(&l, 6) != 12 || l.n != 7) return 2;
    if (f3(0) != 0 || f3(1) != 1 || f3(5) != 7) return 3;
    if (f4(1) != 1002) return 4;
    if (f5() != 12) return 5;
    if (f6(2) != 5) return 6;
    return COUNT != 5;
}
