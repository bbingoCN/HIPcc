// __auto_type with attributes, cleanup among them, and typeof of statement expressions.
int log_[8], n;
struct d { unsigned long ino; struct d *next; };
static void leave(struct d **p) { log_[n++] = (int)(*p)->ino; }
static int f(struct d *a) {
    for (const __auto_type d __attribute__((__cleanup__(leave))) = a; d->ino < 5; ) { __typeof__(*((&d->ino))) x = 7; return x; }
    return 0;
}
static int g(struct d *a) { __auto_type t = ({ typeof(a) r; if (1) { r = ({ __auto_type m = (a); m; }); } else r = a; r; }); return t->ino; }
static int h(struct d *d) {
    for (int done = 0; !done; done = 1) for (const __auto_type d __attribute__((cleanup(leave), unused)) = ({ d->next; }); !done; done = 1) { typeof(d->ino) x = d->ino; if (x > 100) return 0; n += 0; }
    return n;
}
static int i(struct d *p) { typeof(*({ (void)0; p->next; })) y = *p; return y.ino; }
static int j(struct d *p) { typeof(*({ struct d *q = p, *z = q; { int q; } if (z) z++; q->next; })) y = *p; return y.ino; }
static int k(struct d *p) { _Static_assert(__builtin_types_compatible_p(typeof(*({ (void)0; p->next; })), struct d), ""); return sizeof(({ typeof(*p) q = *p; char c[3]; q; })); }
static int l(struct d *p) { return sizeof(({ char c = 1; c; })) * 10 + sizeof(({ short s[3]; s; })); }
struct opt { void *tail[0]; char x; void *flex[] __attribute__((aligned(16))); };
static unsigned m(void) { struct opt *o; return __alignof__(o->flex); }
int main(void) {
    struct d b = { 9 }, a = { 3, &b };
    if (f(&a) != 7) return 1;
    if (n != 1 || log_[0] != 3) return 2;
    if (g(&a) != 3) return 3;
    if (h(&a) != 2 || log_[1] != 9) return 4;
    if (i(&a) != 3 || j(&a) != 3) return 5;
    if (k(&a) != 16) return 6;
    if (l(&a) != 18) return 7;
    if (m() != 8 && m() != 16) return 8;
    return 0;
}
