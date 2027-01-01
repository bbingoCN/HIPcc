// The values of macros in #if: how far their operators reach, arguments, names that are changed later.
#include <stdio.h>

#define A 1
#define B 2
#define SUM A + B
#define PAREN (A + B)
#define ENC(major, minor) ((major) << 16 | (minor) << 8)
#define LOOSE(x) (x * 2)
#define TWICE(x) ENC(x, x)
#define SELF SELF
#define LOOP1 LOOP2
#define LOOP2 LOOP1
#define VER_2_74 (ENC (2, 74))
#define MAJ 2
#define MIN 80
#define CUR (ENC (MAJ, MIN))
#define MAX_ALLOWED CUR
#define __AC(X,Y) (X##Y)
#define _AC(X,Y) __AC(X,Y)
#define _UL(x) (_AC(x, UL))
#define _BITUL(x) (_UL(1) << (x))
#define SHIFT 12
#define SIZE (_AC(1,UL) << SHIFT)
#define MASK (~(SIZE-1))
#define HASF defined(A)
#define OBJ ENC
#define NONE
#define EMPTY_CALL() (7)
#define DROP(x) 5
#define ID(x) x
#define PICK(a, b) ((a) ? (b) : 0)

int main(void) {
#if SUM * 2 == 5
    printf("%d ", 1);
#endif
#if PAREN * 2 == 6
    printf("%d ", 2);
#endif
#if MAX_ALLOWED >= VER_2_74 && MAX_ALLOWED == 0x25000
    printf("%d ", 3);
#endif
#if LOOSE(1 + 2) == 5
    printf("%d ", 4);
#endif
#if LOOSE((1 + 2)) == 6
    printf("%d ", 5);
#endif
#if TWICE(1 + 1) == ENC(2, 2)
    printf("%d ", 6);
#endif
#if SELF == 0 && LOOP1 == 0
    printf("%d ", 7);
#endif
#if SIZE == 4096 && (MASK & 0xFFF) == 0 && MASK > 0
    printf("%d ", 8);
#endif
#if HASF
    printf("%d ", 9);
#endif
#if OBJ(1, 1) == 0x10100
    printf("%d ", 10);
#endif
#if EMPTY_CALL() == 7 && DROP(foo bar) == 5
    printf("%d ", 11);
#endif
#if ID(1) + ID(2) == 3 && ID(1 + 1) * 2 == 3
    printf("%d ", 12);
#endif
#undef MIN
#define MIN 70
#if MAX_ALLOWED >= VER_2_74
    printf("wrong ");
#else
    printf("%d ", 13);
#endif
#if PICK(1, 6) == 6
    printf("%d ", 14);
#endif
#if (SUM) * 2 == 6 && 2 * SUM == 4
    printf("%d ", 15);
#endif
#if _BITUL(4) == 16 && _BITUL(63) > 0
    printf("%d ", 16);
#endif
#if -1 > _UL(0)
    printf("%d ", 17);
#endif
#if ENC(1, 1) - ENC(1, 0) == 256 || NOPE
    printf("%d ", 18);
#endif
#if 1 || ENC(1, 1) / 0
    printf("%d ", 19);
#endif
    printf("\n");
    return 0;
}
