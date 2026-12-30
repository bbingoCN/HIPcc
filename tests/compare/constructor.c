/* constructor and destructor functions; GLib's resources and static types register themselves with them. */
int printf(const char *, ...); int fflush(void *);
#define C __attribute__((constructor))
C static void a(void) { printf("a\n"); }
static void C b(void) { printf("b\n"); }
static void __attribute__((__constructor__)) c(void);
static void c(void) { printf("c\n"); }
C void d(void) { printf("d\n"); }
static void __attribute__((destructor)) e(void);
static void e(void) { printf("e\n"); fflush(0); }
__attribute__((constructor(200))) static void early(void) { printf("early\n"); }
int main(void) { printf("main\n"); return 0; }
