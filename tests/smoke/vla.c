// Arrays of variable length and alloca, in the places where their size and memory matter.
extern int printf(const char *, ...);
extern void *memset(void *, int, unsigned long);
static int id(int x) { return x; }
static int sum(int n, int a[n][n]) { int s = 0; for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) s = s * 3 + a[i][j]; return s; }
static long rows(int n, int m, int (*p)[n][m]) { return (char *)(p + 1) - (char *)p; }
static int fill(char *p, int n, int v) { memset(p, v, n); return p[n - 1]; }
static int add(int a, int b, int c) { return a * 100 + b * 10 + c; }
static long loop(int n) { // the memory of the block is free again in every round
    char *first = 0; long d = 0;
    for (int i = 0; i < 100000; i++) { char v[n * 1000]; v[0] = v[n * 1000 - 1] = 1; if (!first) first = v; d += first - v; if (i % 3 == 1) continue; if (i == 99998) break; }
    return d;
}
static int jump(int n) { int k = 0; again: { int v[n + k]; v[n + k - 1] = 7; if (k++ < 50000) goto again; return v[n + k - 2]; } }
int main(void) {
    int n = id(3), c[3][3] = { { 1, 2, 3 }, { 4, 5, 6 }, { 7, 8, 9 } };
    if (sum(n, c) != 14757) return 1;
    int b[n][n + 1];
    for (int i = 0; i < n; i++) for (int j = 0; j <= n; j++) b[i][j] = i * 10 + j;
    if (b[2][3] != 23 || b[1][0] != 10 || sizeof b != 48 || sizeof b[0] != 16 || sizeof(int[n][2]) != 24) return 2;
    int (*p)[n + 1] = b; p++; if ((*p)[2] != 12 || p[1][1] != 21 || p - b != 1 || (*--p)[3] != 3) return 3;
    p += 2; if ((*p)[0] != 20 || &b[3] - p != 1) return 4;
    typedef short row[n]; row r[2]; n = 100; if (sizeof(row) != 6 || sizeof r != 12) return 5; n = 3;
    if (rows(4, 5, 0) != 80) return 6;
    if (add(1, fill(__builtin_alloca(n * 16), n * 16, 5), 3) != 153) return 7;
    int x = 1 + (2 + (4 + fill(__builtin_alloca(40), 40, 8)) * id(2)) * id(3); if (x != 79) return 8;
    char *q[3]; q[id(1)] = __builtin_alloca(24); q[id(2)] = __builtin_alloca(24); fill(q[1], 24, 1); fill(q[2], 24, 2); if (q[1][23] != 1 || q[2][0] != 2) return 9;
    double f = 1.5 + ({ double v[n]; v[2] = id(2); v[2]; }) * 2.0; if (f != 5.5) return 10;
    if (loop(5) != 0) return 11;
    if (jump(4) != 7) return 12;
    struct s { int a, b; } *t = __builtin_alloca(sizeof *t * n); t[2].b = 4; struct s u[n]; u[2] = t[2]; if (u[2].b != 4) return 13;
    return 0;
}
