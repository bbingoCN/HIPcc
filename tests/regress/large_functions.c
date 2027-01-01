/* Functions that are large enough to be compiled by several workers: see gpu_fork.hpp. Everything that leaves a statement,
   or that the code after it has to know, has to survive that. */
#define R4(...) __VA_ARGS__ __VA_ARGS__ __VA_ARGS__ __VA_ARGS__
#define R16(...) R4_(__VA_ARGS__ __VA_ARGS__ __VA_ARGS__ __VA_ARGS__)
#define R4_(...) __VA_ARGS__ __VA_ARGS__ __VA_ARGS__ __VA_ARGS__
#define WORK(v) { int a_ = v + 1, b_ = a_ * 3; v = (b_ - 3) / 3; v ^= 0; if (v < 0 && a_ > b_) v = -v; }
#define MUCH(v) R16(WORK(v))

static int calls;
static int note(int x) { calls++; return x; }

static int chain(int c, int n) {
    int r = 0;
#define ARM(k) if (c == k && note(n) > k - 1000) { if (n == k) goto out; r = note(k) + n; if (r == 5000) return -1; }
#define ARMS(k) ARM(k) else ARM(k + 1) else ARM(k + 2) else ARM(k + 3) else ARM(k + 4) else ARM(k + 5) else ARM(k + 6) else ARM(k + 7)
    ARMS(0) else ARMS(8) else ARMS(16) else ARMS(24) else ARMS(32) else r = -2;
    return r;
out:
    return 77;
}

static int cases(int c) {
    int r = 0;
    for (int i = 0; i < 3; i++) {
        switch (c + i) {
#define CASE(k) case k: r += k; if (r > 10000) break; r += note(1); break;
#define CASES(k) CASE(k) CASE(k + 1) CASE(k + 2) CASE(k + 3) CASE(k + 4) CASE(k + 5) CASE(k + 6) case k + 7: r += 7; /* falls through */
            CASES(0) CASES(8) CASES(16) CASES(24)
            CASES(32)
            case 40: MUCH(r) r += 1000; continue;
            case 41 ... 50: r += 5; break;
            default: r += 100000; if (c == 60) return r; break;
            CASES(64)
            case 72: r += 9;
        }
        r++;
    }
    return r;
}

static int jumps(int n) {
    int r = 0, i;
    for (i = 0; i < n; i++) {
        MUCH(r)
        if (i == 3) { MUCH(r) continue; }
        if (i == 7) { MUCH(r) break; }
        if (i == 5) { MUCH(r) goto there; }
        r += i;
        if (r > 1000) { MUCH(r) goto done; }
        { MUCH(r)
there:    r += 100; MUCH(r) }
        while (1) { MUCH(r) if (r % 2) { r++; MUCH(r) break; } r += 3; MUCH(r) }
    }
    if (n == 2) { MUCH(r) return r + 1; }
done:
    MUCH(r)
    return r;
}

static int order[8], left;
static void leave(int *p) { order[left++] = *p; }
static int cleanups(int n) {
    __attribute__((cleanup(leave))) int a = 1;
    for (int i = 0; i < 2; i++) {
        __attribute__((cleanup(leave))) int b = 2;
        MUCH(n)
        if (n == 5) { __attribute__((cleanup(leave))) int c = 3; MUCH(n) break; }
        if (n == 6) { MUCH(n) return n; }
        MUCH(n)
    }
    return n + 1;
}

struct row { int n; const char *name; int (*f)(int); short s[2]; };
static int rows(int i, int j) {
    enum { LAST = 7 };
    static int here = 3;
#define ROW(k) { k, "row " #k, note, { k * 2, LAST } }, { k + 1, "next", 0, { [1] = sizeof(i) } },
    static const struct row t[] = { ROW(0) ROW(2) ROW(4) ROW(6) ROW(8) ROW(10) ROW(12) ROW(14) { -1, (const char *)&here } };
    if (sizeof t / sizeof *t != 17 || *(int *)t[16].name != 3) return -1;
    return t[i].n + t[i].name[j] + t[i].s[0] + t[i].s[1] + (t[i].f ? t[i].f(1) : 0);
}

static long values(int a, long b, unsigned char *p) {
#define TERM(x) ((x) * 3 + ((x) >> 1) - (note(x) & 1) + ({ int t_ = (x); t_ += a; t_ > 5 ? t_ : -t_; }))
#define TERMS(x) (TERM(x) + TERM(x + 1) + TERM(x + 2) + TERM(x + 3) + TERM(x + 4) + TERM(x + 5))
    unsigned char c = TERMS(a);
    long l = (long)(TERMS(c)) + b;
    double d = TERMS(a + 1);
    p[a & 1] = TERMS(c + 2);
    struct { int x; unsigned short y; char *q; } s = { .y = TERMS(3), .x = (TERMS(a)), .q = (char *)(p + (TERMS(0) & 1)) };
    return note((int)(TERMS(a))) + l + (long)d + p[a & 1] + s.x + s.y + (s.q - (char *)p);
}

static int types(void) {
    int other;
    other = 8;
    MUCH(calls)
    { struct local { char c[3]; } v; typedef struct local T; int n = 0;
      R4(MUCH(n)) n += sizeof(v) + sizeof(struct local) + sizeof(T); MUCH(n)
      return n + other; }
}

static int computed(int n) {
    static void *const to[] = { &&zero, &&one, &&two, &&end };
    int r = 0;
    goto *to[n & 3];
zero: MUCH(r) r += 1; { MUCH(r) n++; goto *to[n & 3]; }
one:  MUCH(r) r += 10; { MUCH(r) n++; goto *to[n & 3]; }
two:  MUCH(r) r += 100; { MUCH(r) n++; goto *to[n & 3]; }
end:  MUCH(r) return r;
}

int main(void) {
    for (int i = 0; i < 40; i++) {
        calls = 0;
        if (chain(i, i + 1) != 2 * i + 1 || calls != 2 || chain(i, i) != 77) return 1;
    }
    calls = 0;
    if (chain(40, 1) != -2 || calls) return 2;
    if (chain(-1, 0) != -2) return 3;
    /* The numbers from here on are what clang's code returns. */
    if (cases(0) != 9 || cases(6) != 35 || cases(38) != 2047 || cases(49) != 100013 || cases(60) != 100000 || cases(70) != 99) return 4;
    static const int after[] = { 0, 104, 207, 312, 312, 420, 524, 634, 634 };
    for (int i = 0; i < 9; i++) if (jumps(i) != after[i]) return 5;
    if (cleanups(5) != 6 || left != 3 || order[0] != 3 || order[1] != 2 || order[2] != 1) return 6;
    left = 0;
    if (cleanups(6) != 6 || left != 2 || order[0] != 2 || order[1] != 1) return 7;
    left = 0;
    if (cleanups(7) != 8 || left != 3 || order[0] != 2 || order[1] != 2 || order[2] != 1) return 8;
    if (rows(0, 4) != 56 || rows(5, 0) != 119 || rows(14, 5) != 102) return 9;
    unsigned char p[2] = { 0, 0 };
    if (values(4, 1000, p) != 7163 || p[0] != 30) return 10;
    if (types() != 17) return 11;
    if (computed(0) != 111 || computed(2) != 100 || computed(3) != 0) return 12;
    return 0;
}
