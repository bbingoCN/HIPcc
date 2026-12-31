// A struct that is read late, because of a sizeof, with unnamed structs in it whose own members take several rounds.
#include <stdio.h>
typedef unsigned short u16;
struct outer {
    char first[6] __attribute__((aligned(sizeof(u16))));
    struct { struct l6 *p; struct l5 { struct l4 { struct l3 { struct l2 { struct l1 { long a[3]; } x; char c; } x; char c; } x; char c; } x; char c; } x; } own;
};
struct n1 { long a[3]; }; struct n2 { struct n1 x; char c; }; struct n3 { struct n2 x; char c; }; struct n4 { struct n3 x; char c; }; struct n5 { struct n4 x; char c; };
struct late {
    int n;
    char address[6] __attribute__((aligned(sizeof(u16))));
    struct { struct n5 x; char y; } ext;
    union { struct { struct n5 x; int z; } a; struct { char c; struct n4 x[2]; } b; char c; } u;
    struct { char addr[6]; union { struct { int i; struct n5 x; } ap; struct { void *p; } client; }; _Bool started; } links[15];
    u16 valid;
};
struct holds { char c; struct late x[2]; char d; };
int main(void)
{
    printf("%zu %zu %zu\n", sizeof(struct n5), sizeof(struct outer), sizeof(struct l5));
    printf("%zu %zu %zu %zu %zu\n", sizeof(struct late), __builtin_offsetof(struct late, ext), __builtin_offsetof(struct late, u), __builtin_offsetof(struct late, links), __builtin_offsetof(struct late, valid));
    printf("%zu %zu %zu\n", sizeof(struct holds), __builtin_offsetof(struct holds, d), __builtin_offsetof(struct late, links[1].ap.x));
    return 0;
}
