/* __thread and _Thread_local variables, with and without initializers, and the errno of glibc. */
typedef unsigned long pthread_t; int pthread_create(pthread_t *, const void *, void *(*)(void *), void *); int pthread_join(pthread_t, void **); int printf(const char *, ...);
__thread int counter = 5; static _Thread_local long zero[4]; extern __thread int counter; __thread struct { char c; int *p; } later; static __thread char text[8] = "abc"; int shared = 1; __thread int *ptr = &shared;
static int step(void) { static __thread int calls; static __thread int from7 = 7; calls++; from7 += 2; return calls * 100 + from7; }
static int work(int k) { for (int i = 0; i < k; i++) { counter++; zero[2] += 3; step(); } later.p = &counter; text[0]++; int *p = &counter; *p += 1; return *later.p == 5 + k + 1 && zero[2] == 3 * k && step() == (k + 1) * 100 + 7 + 2 * (k + 1) && text[0] == 'b' && ptr == &shared && !later.c; }
static void *run(void *k) { return (void *)(long)work((int)(long)k); }
int main(void) { pthread_t t[4]; int ok = 1; for (long i = 0; i < 4; i++) pthread_create(&t[i], 0, run, (void *)(i + 1)); for (int i = 0; i < 4; i++) { void *r; pthread_join(t[i], &r); ok &= (int)(long)r; } ok &= work(9); if (!ok) printf("threads share a variable\n"); return !ok; }
