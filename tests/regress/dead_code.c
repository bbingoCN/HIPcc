// Code that can never run must not refer to anything: gone() does not exist, so a leftover call fails to link.
extern int gone(int);
extern int gone_data[];
#define always_inline inline __attribute__((always_inline))
#define WARN(c) ({ int r = !!(c); if (__builtin_expect(!!(r), 0)) hits++; __builtin_expect(!!(r), 0); })
#define ENABLED 0
static int hits, seen;
__attribute__((noinline)) static int opaque(int x) { __asm__("" : "+r"(x)); return x; }

// the value of a statement expression
static int warned(int x) { if (WARN(!ENABLED)) return 7; return gone(x); }

// a flag that every path sets to the same value
static int same_flag(int x) {
    _Bool set = 0;
    if (opaque(x)) { set = ENABLED; seen++; }
    if (set) return gone(x);
    return x;
}

// a flag that stays the same around a loop
static int flag_in_loop(int n) {
    int found = 0, s = 0;
    for (int i = 0; i < n; i++) { if (found) s += gone(i); s += opaque(i); }
    return s;
}

// functions and tables that only dead code uses
static int only_dead_calls(int x) { return gone(x) + 1; }
static int only_dead_table_calls(int x) { return gone(x) + 2; }
struct ops { int (*f)(int); };
static const struct ops dead_ops = { only_dead_table_calls };
static const struct ops *dead_ops_pointer = &dead_ops;
static int uses_dead(int x) { int on = ENABLED; if (on) return only_dead_calls(x) + dead_ops_pointer->f(x); return x; }

// after a call that does not return
__attribute__((noreturn, noinline)) static void leave_now(int code) { __builtin_exit(code); }
_Noreturn void leave_too(int code);
void leave_too(int code) { __builtin_exit(code); }
static int after_noreturn(int x) { if (opaque(x) == 12345) { leave_now(3); gone(x); } if (opaque(x) == 12346) { leave_too(4); return gone(x); } return x; }
static int after_unreachable(int x) { if (opaque(x) == 12345) { __builtin_unreachable(); gone(x); } return x; }

// arguments of functions that do nothing
__attribute__((noinline)) static void nothing(int *a, int *b) { }
static void nothing_after_all(int *a, int *b, _Bool on) { if (ENABLED && on) gone(a - b); }
static void calls_nothing(void) { nothing(gone_data, gone_data + 1); nothing_after_all(gone_data, gone_data + 2, 1); }

// (void) of a struct or a pointer reads nothing
extern const struct token { char c[4]; } gone_token, *gone_pointer;
static void discarded(void) { (void)(gone_token); (void)gone_token; (void)(gone_pointer); }

// a switch in an inlined function, and a state that can't be 0 where it is checked
enum state { done, locked, saved, lockless };
struct tmp { enum state state; unsigned long data; };
extern void gone_bug(void), gone_invalid(void);
static always_inline void next(struct tmp *t, int *lock, enum state target) {
    switch (t->state) {
    case done: gone_bug(); return;
    case locked: case saved: t->state = done; return;
    case lockless: if (!opaque(*lock)) { t->state = done; return; } break;
    }
    switch (target) {
    case done: gone_invalid(); return;
    case locked: ++*lock; t->state = locked; return;
    case saved: t->data = *lock; ++*lock; t->state = saved; return;
    case lockless: t->data = 5; return;
    }
}
static int scoped(int retry) {
    int lock = retry, rounds = 0;
    for (struct tmp t = { .state = lockless, .data = 1 }; t.state != done; next(&t, &lock, saved)) rounds += opaque(1);
    return rounds * 10 + lock;
}

// a function with arguments on the stack that is only called once, with a constant
struct wide { long a, b, c, d, e; };
static int many_arguments(int a, int b, int c, int d, int e, int f, int g, struct wide w, int order) {
    int s = opaque(a) + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + (int)w.a + (int)w.e;
    if (order) s += gone(order);
    for (int i = 0; i < 40; i++) s += opaque(i) & 1;
    return s;
}
static int calls_many(int v) { int order = 0; struct wide w = { v, 2, 3, 4, 50 }; return many_arguments(v, 1, 1, 1, 1, 1, v, w, order); }

// the labels of an `asm goto` in copies of a function, and in copies of those
static always_inline int asm_jump(int v) { __asm__ goto("testl %0, %0; jnz %l1" : : "r"(v) : "cc" : yes); return 1; yes: return 2; }
static always_inline int asm_jumps(int v) { return asm_jump(v) * 10 + asm_jump(!v); }
static int copies(int v) { return asm_jumps(v) * 100 + asm_jumps(!v); }

// a constant that is only known from the flags of the op before
static inline unsigned long masked(unsigned long x) { return x & ENABLED; }
static inline _Bool has_feature(unsigned long x) { return !!(masked(x) & 2); }
static int without_feature(int x) { if (has_feature(x)) return gone(x); return x; }
static inline _Bool masked_is_set(unsigned long x) { return x & ENABLED; }
static int without_flag(int x) { if (masked_is_set(x)) return gone(x); return x; }

int main(void) {
    if (calls_many(opaque(3)) != 3 + 20 + 21 + 3 + 50 + 20) return 8;
    if (copies(opaque(0)) != 1221 || copies(opaque(1)) != 2112) return 7;
    if (warned(1) != 7 || hits != 1) return 1;
    if (same_flag(3) != 3 || seen != 1 || same_flag(0) != 0 || seen != 1) return 2;
    if (flag_in_loop(5) != 10) return 3;
    if (uses_dead(4) != 4) return 4;
    if (after_noreturn(5) != 5 || after_unreachable(6) != 6) return 5;
    calls_nothing();
    discarded();
    if (without_feature(opaque(6)) != 6 || without_flag(opaque(7)) != 7) return 9;
    if (scoped(0) != 10 || scoped(1) != 22) return 6;
    return 0;
}
