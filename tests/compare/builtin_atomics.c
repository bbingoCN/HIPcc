/* The __atomic_* and __sync_* builtins: calls to undefined functions, and __atomic_load, _store and _exchange crash.
   Waytator needs __atomic_load_n, _store_n, _load, _store; g_atomic_*, g_once_init_enter and g_clear_pointer need more. */
#include <stdio.h>
typedef unsigned char u8;
struct o { int a; long l; void *p; u8 c; };
#define SEQ __ATOMIC_SEQ_CST
#ifndef __ATOMIC_SEQ_CST
#error "HIPcc doesn't predefine __ATOMIC_SEQ_CST"
#endif
int main(void) {
    struct o o = { 3, 3000000000L, &o, 250 }, *q = &o; int i, e, n; long l; void *p;
    printf("%d %ld %d %d\n", __atomic_load_n(&q->a, SEQ), __atomic_load_n(&q->l, __ATOMIC_RELAXED), __atomic_load_n(&q->p, __ATOMIC_ACQUIRE) == &o, __atomic_load_n(&q->c, 0));
    __atomic_store_n(&q->a, 7, SEQ); __atomic_store_n(&q->l, -5L, __ATOMIC_RELEASE); __atomic_store_n(&q->c, 300, 0); printf("%d %ld %d\n", o.a, o.l, o.c);
    __atomic_load(&q->a, &i, SEQ); n = 9; __atomic_store(&q->a, &n, SEQ); __atomic_exchange(&q->a, &i, &e, SEQ); printf("%d %d %d\n", i, e, o.a);
    __atomic_load(&q->p, &p, SEQ); printf("%d\n", p == &o);
    i = __atomic_exchange_n(&q->a, 1, SEQ); printf("%d %d\n", i, o.a);
    i = __atomic_fetch_add(&q->a, 5, SEQ); printf("%d %d\n", i, o.a);
    i = __atomic_fetch_sub(&q->a, 2, SEQ); printf("%d %d\n", i, o.a);
    l = __atomic_fetch_add(&q->l, 1L << 33, SEQ); printf("%ld %ld\n", l, o.l);
    i = __atomic_fetch_or(&q->a, 8, SEQ); i += 100 * __atomic_fetch_and(&q->a, 12, SEQ); i += 10000 * __atomic_fetch_xor(&q->a, 5, SEQ); printf("%d %d\n", i, o.a);
    i = __atomic_add_fetch(&q->a, 1, SEQ); e = __atomic_sub_fetch(&q->a, 2, SEQ); n = __atomic_or_fetch(&q->a, 64, SEQ); printf("%d %d %d\n", i, e, n);
    e = o.a; i = __atomic_compare_exchange_n(&q->a, &e, 70, 0, SEQ, SEQ); printf("%d %d %d\n", i, e, o.a);
    e = 1; n = 5; i = __atomic_compare_exchange(&q->a, &e, &n, 0, SEQ, SEQ); printf("%d %d %d\n", i, e, o.a);
    q->c = 0; i = __atomic_test_and_set(&q->c, SEQ); i = i * 10 + __atomic_test_and_set(&q->c, SEQ); __atomic_clear(&q->c, SEQ); printf("%d %d\n", i, o.c);
    __atomic_thread_fence(SEQ); __atomic_signal_fence(SEQ); __sync_synchronize();
    q->a = 3; i = __sync_fetch_and_add(&q->a, 1); i = i * 10 + __sync_add_and_fetch(&q->a, 1); i = i * 10 + __sync_sub_and_fetch(&q->a, 1); printf("%d %d\n", i, o.a);
    i = __sync_bool_compare_and_swap(&q->a, 4, 6); i = i * 10 + __sync_val_compare_and_swap(&q->a, 4, 9); printf("%d %d\n", i, o.a);
    i = __sync_lock_test_and_set(&q->a, 1); __sync_lock_release(&q->a); printf("%d %d\n", i, o.a);
    return 0;
}
