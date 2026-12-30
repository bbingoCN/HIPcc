/* cleanup functions: goto, break, return and statement expressions leave scopes; assignments don't switch them off. */
int printf(const char *, ...); int strcmp(const char *, const char *);
static char log_[400], *lp = log_; static void put(int v) { lp += __builtin_sprintf(lp, "%d ", v); }
static int bad; static void T(int n, const char *want) { if (strcmp(log_, want)) { printf("check %d: got '%s', want '%s'\n", n, log_, want); bad = 1; } lp = log_; *lp = 0; }
static void bye(int *p) { put(*p); }
#define A __attribute__((cleanup(bye)))
struct s { int a; double d; }; static struct s cur = { 1, 2.5 }; static void wipe(struct s **p) { (*p)->a = 9; (*p)->d = 9; put(7); }
static int leave(int k) { A int o = 1; { A int in = 2; if (k == 1) goto out; if (k == 2) return 3; } put(5); out: return o; }
static void loop(void) { for (int i = 0; i < 3; i++) { A int x = 10 + i; if (i == 1) goto done; } done: put(0); }
static void back(void) { int n = 0; again:; A int x = 20 + n; if (n++ < 2) goto again; put(0); }
static void forward(void) { A int x = 1; if (x) goto in; x = 2; in: put(x); }
static void for_scope(int k) { for (A int x = 3; x < 6; x++) { if (k) goto out; if (x == 5) break; } out: put(0); }
static void constant(void) { A int x = 1; x = 5; }
static struct s by_value(void) { __attribute__((cleanup(wipe))) struct s *p = &cur; return *p; }
static long double ldv(void) { A int x = 4; long double r = 1.5L; return r + x; }
int main(void) {
    leave(1); T(1, "2 1 "); leave(2); T(2, "2 1 "); leave(0); T(3, "2 5 1 "); loop(); T(4, "10 11 0 "); back(); T(5, "20 21 0 22 "); forward(); T(6, "1 1 "); for_scope(1); T(7, "3 0 "); for_scope(0); T(8, "5 0 ");
    constant(); T(9, "5 "); struct s v = by_value(); T(10, "7 "); if (v.a != 1 || v.d != 2.5) { printf("return value was changed\n"); bad = 1; } if (ldv() != 5.5L) bad = 1; T(11, "4 ");
    int e = ({ A int y = 6; y + 1; }); T(12, "6 "); struct s w = ({ cur.a = 3; __attribute__((cleanup(wipe))) struct s *p = &cur; *p; }); T(13, "7 "); if (e != 7 || w.a != 3) { printf("statement expression\n"); bad = 1; }
    return bad;
}
