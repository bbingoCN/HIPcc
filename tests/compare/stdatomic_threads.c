/* LINK: -lpthread
   include/stdatomic.h does plain loads and stores, so threads lose updates and curl's lock (lib/easy_lock.h) lets two in. */
#include <stdio.h>
#include <pthread.h>
#include <stdatomic.h>
static atomic_int n, lock; static int guarded;
static atomic_uint cas;
static void *work(void *p) {
    for (int i = 0; i < 200000; i++) {
        atomic_fetch_add(&n, 1);
        while (atomic_exchange_explicit(&lock, 1, memory_order_acquire)) ;
        guarded++;
        atomic_store_explicit(&lock, 0, memory_order_release);
        unsigned o = atomic_load(&cas); while (!atomic_compare_exchange_weak(&cas, &o, o + 1)) ;
    }
    return 0;
}
int main(void) {
    pthread_t t[4];
    for (int i = 0; i < 4; i++) pthread_create(&t[i], 0, work, 0);
    for (int i = 0; i < 4; i++) pthread_join(t[i], 0);
    printf("%d %d %u\n", atomic_load(&n), guarded, atomic_load(&cas));
    return 0;
}
