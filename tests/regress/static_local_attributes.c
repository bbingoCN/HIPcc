// Attributes of a static variable inside a function count in every position, also after the `*`. Nothing uses the
// variables with `used`, so a compiler that removes unused data has to notice it.
#define USED(sec) __attribute__((__used__)) __attribute__((__section__(sec)))
#define ALIGNED(n) __attribute__((aligned(n)))
int one = 1, two = 2, three = 3, four = 4, five = 5;
extern int *__start_kept[], *__stop_kept[];
static inline __attribute__((always_inline)) void inlined(void) { static int *USED("kept") a = &one; }
void before(void)     { USED("kept") static int *a = &two; }
void after_star(void) { static int *USED("kept") a = &three; }
void after_name(void) { static int *a USED("kept") = &four; }
void second(void)     { static int *a, *USED("kept") b = &five; (void)a; }
static void close_it(int **p) { **p += 10; }
static int cleaned(void) { int n = 1; { int *__attribute__((cleanup(close_it))) p = &n; (void)p; } return n; }
static char *aligned_name(void) { static char pad, c ALIGNED(64); (void)pad; return &c; }
static char *aligned_star(void) { static char pad, *ALIGNED(64) c; (void)pad; return (char *)&c; }
static char *aligned_data(void) { static char pad = 1, c ALIGNED(128) = 2; (void)pad; return &c; }
static long local_star(void) { char pad = 0, *ALIGNED(16) c = &pad; return (long)&c + *c; }

int main(void) {
    inlined(); before(); after_star(); after_name(); second();
    int sum = 0;
    for (int **p = __start_kept; p < __stop_kept; p++) sum += (1 << **p);
    if (sum != (1 << 1) + (1 << 2) + (1 << 3) + (1 << 4) + (1 << 5)) return 1;
    if (cleaned() != 11) return 2;
    if ((unsigned long)aligned_name() % 64) return 3;
    if ((unsigned long)aligned_star() % 64) return 4;
    if ((unsigned long)aligned_data() % 128 || *aligned_data() != 2) return 5;
    if (local_star() % 16) return 6;
    return 0;
}
