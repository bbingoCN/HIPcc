// The compiler may only remember the value of a variable while nothing else can change it.
static int set(int *p, int v) { *p = v; return 1; }
static int f1(void) { int v = 0; if (set(&v, 5) && v) return v; return 0; }
static int f2(void) { int v, *p = &v; v = 0; *p = 3; if (v) return v; return 0; }
static int f3(int c) { int v = 0; c && (v = 7); if (v) return v; return 0; }
static int f4(int c) { int v = 0; c ? (v = 8) : 0; if (v) return v; return 0; }
static int f5(int c) { int v = 1; c || (v = 0); if (v) return v; return 9; }
static int f6(void) { unsigned char v; v = 300; return v == 44; }
static int f7(void) { int r = 0, v = 0; for (int i = 0; i < 3; i++) { if (v) r++; v = 1; } return r; }
static int f8(void) { int v = 0; int *p = &(v); (*p)++; return v == 1; }
static int f9(void) { int r = 0, c = 0; switch (2) { case 1: if (0) { case 2: r = 5; } c = 1; } return r * 10 + c; }

// A string that goes on in the next line of a macro.
#define TABLE \
"\1\1ab\
\0c"
static const char table[] = TABLE;

int main(void) {
    if (f1() != 5 || f2() != 3) return 1;
    if (f3(1) != 7 || f3(0) != 0 || f4(1) != 8 || f4(0) != 0 || f5(0) != 9 || f5(1) != 1) return 2;
    if (!f6() || f7() != 2 || !f8() || f9() != 51) return 3;
    return sizeof(table) != 7 || table[4] != 0 || table[5] != 'c';
}
