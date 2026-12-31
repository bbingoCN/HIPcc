// An enum with many constants that have a formula of their own, with casts, next to ones that continue or use others.
#include <stdio.h>
#define SHIFT_TYPE(t) ((unsigned long long)(t) << 32)
#define KEY(t, b, l) ((SHIFT_TYPE(t)) | ((unsigned long long)(b) << 8) | ((unsigned long long)(l) << 4))
#define ROW(n, t) n##0 = KEY(t, 0, 1), n##1 = KEY(t, 1, 2), n##2, n##3 = KEY(t, 3, 4), n##4 = n##3 + 5, n##5, n##6 = KEY(t, 6, 7), n##7 = (n##6 | 3)
#define ROWS(n, t) ROW(n##0, t), ROW(n##1, t + 1), ROW(n##2, t + 2), ROW(n##3, t + 3)
enum key { NONE = 0xff000000000ULL, ROWS(A, 1), ROWS(B, 10), ROWS(C, 20), ROWS(D, 30), ROWS(E, 40), LAST };
enum { PLAIN0 = 1, ROWS(F, 50), FS = (signed char)0x1ff, FU = (unsigned char)0x1ff, FH = (short)0x18000, FW = (unsigned short)-1,
       FI = (int)0xffffffffu, FB = (_Bool)256, FL = (long)-1 < 0, FQ = (unsigned)-1 > 0 ? 7 : 8, FZ = (int)sizeof(long) * 3, FN = -(int)3u / 2, FD = (unsigned)-8 / 2 };
enum { N0 = !5, N1 = !0, N2 = (int)!(long)7, N3 = (!sizeof(long)) + 2, N4 = !(_Bool)0 };
enum huge { H0 = ~29ull, H1, H2 = 5 }; enum plain_huge { P0 = 0xfffffffffffffff0, P1, P2 }; enum minus_huge { M0 = -5ull, M1 = 1 };
enum minus_unsigned { U0 = -5u, U1 }; enum huge_copy { Q0 = H0, Q1 = 3 }; enum minus { I0 = -5, I1 };
enum both { B0 = -84, B1 = ~99u }; typedef enum { O0 = 0x80000000, O1 = -1 } both_unnamed;
enum small { S0 = (char)65, S1, S2 = (unsigned)3 - 4 > 0, S3 = (long long)1 << 3 };
int main(void)
{
    printf("%zu %zu %llx %llx %llx %llx\n", sizeof(enum key), sizeof(A00), (unsigned long long)NONE, (unsigned long long)A00, (unsigned long long)A02, (unsigned long long)A05);
    printf("%llx %llx %llx %llx\n", (unsigned long long)C17, (unsigned long long)D34, (unsigned long long)E37, (unsigned long long)LAST);
    printf("%llx %llx\n", (unsigned long long)F00, (unsigned long long)F35);
    printf("%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n", (long long)FS, (long long)FU, (long long)FH, (long long)FW, (long long)FI, (long long)FB, (long long)FL, (long long)FQ, (long long)FZ, (long long)FN, (long long)FD);
    printf("%d %d %d %d %zu\n", S0, S1, S2, S3, sizeof(enum small));
    printf("%d %d %d %d %d\n", N0, N1, N2, N3, N4);
    printf("%zu %zu %zu %zu %zu %zu\n", sizeof(enum huge), sizeof(enum plain_huge), sizeof(enum minus_huge), sizeof(enum minus_unsigned), sizeof(enum huge_copy), sizeof(enum minus));
    printf("%d %d %d %d %d %d %d %d\n", H1 > 0, P0 > 0, P1 > 0, P2 > 0, M0 > 0, U0 > 0, Q0 > 0, I0 > 0);
    printf("%zu %zu %d %d\n", sizeof(enum both), sizeof(both_unnamed), (enum both)B1 > 0, (both_unnamed)O1 < 0);
    return 0;
}
