// Calculating with enums of 8 bytes, and of 1 and 2 bytes, which become int.
#include <stdio.h>
enum both { B0 = -84, B1 = ~99u };                    // long
enum wide { W0 = -84, W1 = 0x7fffffffffff };           // long
enum bits { U0 = 1, U1 = 0x8000000000000001 };         // unsigned long
enum __attribute__((packed)) tiny { T0, T1 = 200 };    // unsigned char
enum __attribute__((packed)) tiny_minus { M0 = -100, M1 = 100 };
enum __attribute__((packed)) little { L0, L1 = 60000 }; // unsigned short
enum word { X0, X1 = 5 };                              // unsigned int
#define KIND(x) _Generic((x), int: "int", unsigned: "unsigned", long: "long", unsigned long: "unsigned long", default: "other")
int constant = (enum both)B1 > 0, constant2 = (enum wide)W1 > 0;
__attribute__((noinline)) static int compare(enum both b, enum wide w, enum bits u, enum tiny t, enum tiny_minus m, enum little l, enum word x)
{
    printf("%d %d %d %d %d %d %d %d\n", b > 0, w > 0, u > 5, t > -1, m < 0, l > -1, x > -1, w == W1);
    printf("%ld %ld %lx %d %d %d %u\n", w + 1L, (long)(w - 1), (unsigned long)(u << 1), t - 201, m - 100, l - 60001, x - 6);
    printf("%ld %lx %lx %ld %d\n", (long)-w, (unsigned long)~u, (unsigned long)(u >> 1), (long)(w / 3), !w);
    printf("%s %s %s %s %s %s %s\n", KIND(b + 0), KIND(w + 0), KIND(u + 0), KIND(t + 0), KIND(m + 0), KIND(l + 0), KIND(x + 0));
    printf("%s %s %s\n", KIND(+w), KIND(~u), KIND(-t));
    switch (w) { case W1: puts("W1"); break; case W0: puts("W0"); break; default: puts("none"); }
    return (w ? 1 : 0) + (u && b);
}
int main(void)
{
    enum wide list[] = { W0, W1 }, *p = list;
    long sum = 0;
    for (int i = 0; i < 2; i++) sum += p[i] * 2;
    list[0] += W1; list[1]++;
    printf("%d %d %ld %ld %ld\n", constant, constant2, sum, (long)list[0], (long)list[1]);
    printf("%d %d\n", compare(B1, W1, U1, T1, M0, L1, X1), compare(B0, W0, U0, T0, M1, L0, X0));
    return 0;
}
