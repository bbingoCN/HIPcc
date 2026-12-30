/* A variable with cleanup that is assigned a constant loses its cleanup: a lock that isn't released, a file left open. */
int printf(const char *, ...);
static void bye(int *p) { printf("bye %d;", *p); }
static void drop(char **p) { printf("drop %s;", *p ? *p : "(null)"); }
#define A __attribute__((cleanup(bye)))
#define D __attribute__((cleanup(drop)))
static void a(void) { A int x = 1; x = 5; }
static void b(void) { A int x; x = 5; }
static void c(int k) { A int x = 1; x = k; }
static void d(int k) { A int x = 1; if (k) x = 5; }
static void e(void) { D char *p = "a"; p = ((void *)0); }
static void f(void) { D char *p; p = 0; }
static void g(void) { D char *p = "a"; p = "b"; }
static void h(void) { A int x = 1; x = 5; x++; }
static void i(void) { A int x = 1; A int y = 2; x = 5; }
int main(void) { a(); printf("\n"); b(); printf("\n"); c(7); printf("\n"); d(1); printf("\n"); d(0); printf("\n"); e(); printf("\n"); f(); printf("\n"); g(); printf("\n"); h(); printf("\n"); i(); printf("\n"); return 0; }
