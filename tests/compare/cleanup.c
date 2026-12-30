/* __attribute__((cleanup(f))), which GLib's g_autoptr, g_autofree and g_auto are made of. */
#include <stdio.h>
#include <stdlib.h>
static int depth;
static void bye(int *p) { printf("bye %d\n", *p); }
static void drop(char **p) { printf("drop %s\n", *p ? *p : "(null)"); }
static inline void inl(void *p) { printf("inl %d\n", **(int **)p); }
#define AUTO __attribute__((cleanup(bye)))
static int plain(void) { AUTO int a = 1; __attribute__((__cleanup__(bye))) int b = 2; return a + b; } /* b, then a, after the return value */
static int early(int n) {
    AUTO int a = 10;
    if (n == 0) return a;
    { AUTO int b = 20; if (n == 1) return a++ + b; }
    AUTO int c = 30;
    return n == 2 ? c : -1;
}
static void loops(void) {
    for (int i = 0; i < 4; i++) {
        AUTO int x = 100 + i;
        if (i == 1) continue;
        if (i == 2) break;
        AUTO int y = 200 + i;
        puts("body");
    }
    int n = 0;
    while (n < 2) { AUTO int w = 300 + n; n++; }
    do { AUTO int d = 400; n--; if (n == 1) continue; } while (n > 0);
}
static void sw(int k) {
    switch (k) {
    case 1: { AUTO int a = 501; break; }
    case 2: { AUTO int b = 502; }
    default: { AUTO int c = 503; }
    }
}
static int with_goto(int k) {
    AUTO int o = 600;
    if (k) goto out;
    { AUTO int in = 601; if (!k) goto out; }
    puts("not reached");
out:
    return o;
}
static char *steal(void) {
    __attribute__((cleanup(drop))) char *a = "a", *b = "b";
    char *r = a; a = NULL;
    return r;
}
struct s { int a; long b, c; };
static void sbye(struct s *p) { p->a = -1; printf("sbye %ld\n", p->c); }
static struct s bystruct(void) { __attribute__((cleanup(sbye))) struct s v = { 1, 2, 3 }; return v; }
static double fl(void) { AUTO int a = 700; double d = 2.5; return d * a; }
int main(void) {
    printf("%d\n", plain());
    for (int i = 0; i < 4; i++) printf("early %d\n", early(i));
    loops(); sw(1); sw(2); sw(3);
    printf("%d\n", with_goto(0)); printf("%d\n", with_goto(1));
    puts(steal());
    struct s s = bystruct(); printf("%d %ld %ld\n", s.a, s.b, s.c);
    printf("%g\n", fl());
    int v = 5; { __attribute__((cleanup(inl))) int *p = &v; }
#ifdef __has_attribute
    printf("%d\n", __has_attribute(cleanup) && __has_attribute(__cleanup__));
#endif
    return 0;
}
