/* Initializers of bit-fields: unnamed ones are skipped, neighbours in one unit are kept,
   also in the separate code path for large structs, and packed ones may cross units. */
struct Pad { unsigned a : 4; unsigned : 0; unsigned b : 4; int : 3; unsigned c; };
static struct Pad pad = { 1, 2, 3 };
struct Align { char c; int : 5; };
#define P10 void *a0, *a1, *a2, *a3, *a4, *a5, *a6, *a7, *a8, *a9;
struct Big { P10 struct { P10 } n; int k; unsigned x : 1; unsigned y : 2; unsigned z : 1; };
#define N ((void *)0)
#define N10 N, N, N, N, N, N, N, N, N, N
static struct Big big = { N10, { N10 }, 7, 1, 2, 0 };
#pragma pack(push, 1)
struct Pack { unsigned a : 26; int b : 12; short s; int c : 6; int d : 8; };
#pragma pack(pop)
static struct Pack pack = { 5, -3, 9, -4, 77 };
int main(void) {
    struct Pad lpad = { 4, 5, 6 };
    struct Pack lpack = { 6, -7, 8, -9, -10 };
    if (pad.a != 1 || pad.b != 2 || pad.c != 3 || sizeof pad != 12) return 1;
    if (lpad.a != 4 || lpad.b != 5 || lpad.c != 6) return 2;
    if (big.k != 7 || big.x != 1 || big.y != 2 || big.z != 0) return 3;
    if (sizeof(struct Pack) != 9) return 4;
    if (pack.a != 5 || pack.b != -3 || pack.s != 9 || pack.c != -4 || pack.d != 77) return 5;
    if (lpack.a != 6 || lpack.b != -7 || lpack.s != 8 || lpack.c != -9 || lpack.d != -10) return 6;
    if (sizeof(struct Align) != 2) return 7;
    return 0;
}
