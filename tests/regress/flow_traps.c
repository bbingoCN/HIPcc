// Constants must only be followed as far as they hold.
#include <setjmp.h>
__attribute__((noinline)) static int opaque(int x) { __asm__("" : "+r"(x)); return x; }
__attribute__((noinline)) static void set(int *p, int v) { *p = v; }
static int *kept;
__attribute__((noinline)) static void keep(int *p) { kept = p; }
__attribute__((noinline)) static void set_kept(int v) { *kept = v; }

static int by_pointer(void) { int x = 0; set(&x, 5); return x ? x : -1; }
static int by_alias(void) { int x = 0, *p = &x; *p = 3; if (x) return x; return -1; }
static int by_kept(void) { int x = 0; keep(&x); x = 0; set_kept(4); if (x) return x; return -1; }
static int by_two_pointers(int c) { int x = 0, y = 0, *p = c ? &x : &y; *p = 1; return x * 10 + y; }
static int by_pointer_to_pointer(void) { int x = 0, *p = &x, **q = &p; set(*q, 6); if (!x) return -1; return x; }
static int by_struct(void) { struct { int a, b; } s = { 0, 1 }, *p = &s; p->a = opaque(2); if (s.a) return s.a + s.b; return -1; }
static int by_index(int i) { int a[4] = { 0, 0, 0, 0 }; a[i] = 9; if (a[2]) return a[2]; return -1; }
static int by_union(void) { union { int i; short s[2]; char c[4]; } u; u.i = 0; u.c[1] = 1; if (u.i) return u.i; return -1; }
static int by_part(void) { long x = 0; ((int *)&x)[1] = 1; if (x) return (int)(x >> 32); return -1; }
static int by_asm(void) { int x = 0; __asm__("movl $8, %0" : "=m"(x)); if (x) return x; return -1; }
static int by_asm_pointer(void) { int x = 0; __asm__("movl $8, (%0)" : : "r"(&x) : "memory"); if (x) return x; return -1; }
static int by_copy(void) { struct { int a, b, c, d, e, f, g, h, i, j; } s = { 1 }, t = { 0 }; t = s; if (t.a) return t.a; return -1; }
static int by_memset(void) { int a[8]; a[3] = 0; __builtin_memset(a, 1, sizeof a); if (a[3]) return a[3] & 1; return -1; }

static int in_loop(int n) { int first = 1, s = 0; while (n--) { if (first) s += 100; first = 0; s++; } return s; }
static int nested_loops(int n) { int a = 0, b = 0, s = 0; for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) { if (b) s++; a = 1; } if (a) b = 1; } return s; }
static int into_loop(int n) { int x = 0, s = 0; if (n > 3) { x = 1; goto in; } while (n > 0) { s += 10; in: if (x) s++; n--; } return s; }
static int backwards(int n) { int x = 0; again: if (x) return x; if (n) { x = opaque(n); n = 0; goto again; } return -1; }
static int through_switch(int v) { int x = 0; switch (v) { case 1: x = 1; case 2: x += 2; break; default: x = 5; } if (x == 0) return -1; return x; }
static int computed(int v) { static const void *const t[] = { &&a, &&b }; int x = 0; goto *t[v]; a: x = 1; b: if (x) return 1; return 2; }
static int asm_goto(int v) { int x = 0; __asm__ goto("testl %0, %0; jnz %l1" : : "r"(v) : "cc" : yes); x = 1; if (x) return x; return -1; yes: if (x) return -2; return 2; }

static jmp_buf jb;
static int jumps(void) { volatile int x = 0; if (setjmp(jb)) return x ? x : -1; x = 7; longjmp(jb, 1); }
static int volatiles(void) { volatile int x = 0; __asm__("" : : "r"(&x)); return x ? 1 : 2; }

static int not_zero(int v) { if (v != 0) { v--; if (v == 0) return 1; return 2; } return 3; }
static int not_zero_again(int v) { if (v) { v = opaque(v - 1); if (v) return 1; return 2; } if (v) return -1; return 3; }
static int remembered(int v) { int z = v == 0; v = opaque(v + 1); if (z) return 10 + v; return v; }
static int narrow(int v) { unsigned char c = (unsigned char)v; if (c == 200) return 1; if ((signed char)c == -100) return 2; return 3; }
static int widths(void) { unsigned x = 0xFFFFFFFFu; int y = (int)x; long z = y; unsigned long w = x; if (z == -1 && w == 0xFFFFFFFFul && (x + 1) == 0) return 1; return -1; }
static int signs(int v) { long a = -1; unsigned long b = 1; int r = 0; if (a < (long)b) r |= 1; if ((unsigned long)a > b) r |= 2; if ((unsigned)a > (unsigned)b) r |= 4; return r + opaque(v); }
static int calls_between(void) { int x = 1; int s = x + opaque(2) * (x ? opaque(3) : 9) + (opaque(0) ? 5 : x); return s; }
static int many(int a, int b, int c, int d, int e, int f, int g, int h) { h = 0; if (opaque(a)) h = g; if (h) return a + b + c + d + e + f + g + h; return -1; }
static int va(int n, ...) { __builtin_va_list l; int s = 0; __builtin_va_start(l, n); while (n--) s += __builtin_va_arg(l, int); __builtin_va_end(l); return s; }
static int array_len(int n) { int k = 0; { int a[n]; a[0] = 4; k = a[0]; set(&a[n - 1], 6); k += a[n - 1]; } if (k) return k; return -1; }
static void clean(int *p) { set_kept(*p); }
static int cleaned(void) { int out = 0; keep(&out); { int v __attribute__((cleanup(clean))) = 0; v = 3; } return out ? out : -1; }

#define T(n, e, want) if ((e) != (want)) return n
int main(void) {
    T(1, by_pointer(), 5); T(2, by_alias(), 3); T(3, by_kept(), 4); T(4, by_two_pointers(1), 10); T(5, by_two_pointers(0), 1);
    T(6, by_pointer_to_pointer(), 6); T(7, by_struct(), 3); T(8, by_index(opaque(2)), 9); T(9, by_index(opaque(1)), -1); T(10, by_union(), 256);
    T(11, by_part(), 1); T(12, by_asm(), 8); T(13, by_asm_pointer(), 8); T(14, by_copy(), 1); T(15, by_memset(), 1);
    T(16, in_loop(3), 103); T(17, nested_loops(3), 6); T(18, into_loop(5), 45); T(19, into_loop(2), 20); T(20, backwards(4), 4); T(21, backwards(0), -1);
    T(22, through_switch(1), 3); T(23, through_switch(2), 2); T(24, through_switch(9), 5); T(25, computed(opaque(0)), 1); T(26, computed(opaque(1)), 2);
    T(27, asm_goto(opaque(0)), 1); T(28, asm_goto(opaque(1)), 2); T(29, jumps(), 7); T(30, volatiles(), 2);
    T(31, not_zero(1), 1); T(32, not_zero(2), 2); T(33, not_zero(0), 3); T(34, not_zero_again(1), 2); T(35, not_zero_again(2), 1); T(36, not_zero_again(0), 3);
    T(37, remembered(0), 11); T(38, remembered(4), 5); T(39, narrow(200), 1); T(40, narrow(156), 2); T(41, narrow(456), 1); T(42, widths(), 1);
    T(43, signs(8), 15); T(44, calls_between(), 8); T(45, many(1, 1, 1, 1, 1, 1, 1, 1), 8); T(46, many(0, 1, 1, 1, 1, 1, 1, 1), -1);
    T(47, va(8, 1, 2, 3, 4, 5, 6, 7, 8), 36); T(48, array_len(3), 10); T(49, cleaned(), 3);
    return 0;
}
