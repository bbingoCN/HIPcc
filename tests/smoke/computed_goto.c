// Labels as values: `&&label` and `goto *`.
static int run(const unsigned char *code) {
    static const void *const table[256] = { [0 ... 255] = &&bad, [0] = &&halt, [1] = &&push, [2] = &&add, [3] = &&mul, [4] = &&loop };
    int stack[8], *sp = stack, count = 3;
    const unsigned char *pc = code;
#define NEXT goto *table[*pc++]
    NEXT;
push: *sp++ = *pc++; NEXT;
add:  { int a = *--sp; sp[-1] += a; } NEXT;
mul:  { int a = *--sp, b = sp[-1]; sp[-1] = a * b; NEXT; }
loop: if (--count > 0) { pc = code; } NEXT;
bad:  return -1;
halt: return sp[-1];
}
// In blocks, as an offset, in a variable, and compared.
static int offsets(int i) {
    static const int off[] = { &&one - &&one, &&two - &&one, &&three - &&one };
    void *p = &&three;
    int r = 0, n = 0;
again:
    for (int k = 0; k < 2; k++) {
        int inner = 10 * k;
        if (k == 1) { long pad[4] = { 1, 2, 3, 4 }; r += (int)pad[1]; goto *(&&one + off[i]); }
        r += inner;
    }
one:   r += 1;
two:   r += 2;
three: r += 4;
    if (p == &&three && n++ == 0) { p = &&two; goto *p; }
    if (n == 2) goto again;
    return r;
}
static inline int pick(int x) { void *t[2] = { &&no, &&yes }; goto *t[!!x]; yes: return 10; no: return 20; }
static unsigned long here(void) { return ({ __label__ spot; spot: (unsigned long)&&spot; }); }

// Each block has its own label `retry`.
#define TRIES(n) ({ __label__ retry, out; int i_ = 0; retry: if (++i_ < (n)) goto retry; if (i_ > 100) goto out; i_ += 1000; out: i_; })
static int local_labels(void) {
    int a = TRIES(3), b = TRIES(200), c;
    { __label__ retry; c = 5; goto retry; c = 6; retry: c++; }
    goto retry;
    c = 100;
retry:
    return a * 10 + b + c;
}

int main(void) {
    const unsigned char ok[] = { 1, 2, 1, 3, 2, 1, 4, 3, 0 }, wrong[] = { 1, 2, 77 }, again[] = { 1, 5, 4, 0 };
    if (run(ok) != 20 || run(wrong) != -1 || run(again) != 5) return 1;
    if (offsets(0) != 15 || offsets(1) != 14 || offsets(2) != 12) return 2;
    if (pick(3) != 10 || pick(0) != 20 || pick(1) + pick(0) != 30) return 3;
    if (here() < (unsigned long)here || here() > (unsigned long)here + 200) return 4;
    if (local_labels() != 10030 + 200 + 6) return 5;
    return 0;
}
