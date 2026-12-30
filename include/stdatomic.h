#ifndef _HIP_CC_STDATOMIC_H
#define _HIP_CC_STDATOMIC_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    memory_order_relaxed = 0,
    memory_order_consume = 1,
    memory_order_acquire = 2,
    memory_order_release = 3,
    memory_order_acq_rel = 4,
    memory_order_seq_cst = 5
} memory_order;

typedef _Atomic _Bool              atomic_bool;
typedef _Atomic char               atomic_char;
typedef _Atomic signed char        atomic_schar;
typedef _Atomic unsigned char      atomic_uchar;
typedef _Atomic short              atomic_short;
typedef _Atomic unsigned short     atomic_ushort;
typedef _Atomic int                atomic_int;
typedef _Atomic unsigned int       atomic_uint;
typedef _Atomic long               atomic_long;
typedef _Atomic unsigned long      atomic_ulong;
typedef _Atomic long long          atomic_llong;
typedef _Atomic unsigned long long atomic_ullong;
typedef _Atomic unsigned short     atomic_char16_t;
typedef _Atomic unsigned int       atomic_char32_t;
typedef _Atomic wchar_t            atomic_wchar_t;
typedef _Atomic int_least8_t       atomic_int_least8_t;
typedef _Atomic uint_least8_t      atomic_uint_least8_t;
typedef _Atomic int_least16_t      atomic_int_least16_t;
typedef _Atomic uint_least16_t     atomic_uint_least16_t;
typedef _Atomic int_least32_t      atomic_int_least32_t;
typedef _Atomic uint_least32_t     atomic_uint_least32_t;
typedef _Atomic int_least64_t      atomic_int_least64_t;
typedef _Atomic uint_least64_t     atomic_uint_least64_t;
typedef _Atomic int_fast8_t        atomic_int_fast8_t;
typedef _Atomic uint_fast8_t       atomic_uint_fast8_t;
typedef _Atomic int_fast16_t       atomic_int_fast16_t;
typedef _Atomic uint_fast16_t      atomic_uint_fast16_t;
typedef _Atomic int_fast32_t       atomic_int_fast32_t;
typedef _Atomic uint_fast32_t      atomic_uint_fast32_t;
typedef _Atomic int_fast64_t       atomic_int_fast64_t;
typedef _Atomic uint_fast64_t      atomic_uint_fast64_t;
typedef _Atomic intptr_t           atomic_intptr_t;
typedef _Atomic uintptr_t          atomic_uintptr_t;
typedef _Atomic size_t             atomic_size_t;
typedef _Atomic ptrdiff_t          atomic_ptrdiff_t;
typedef _Atomic intmax_t           atomic_intmax_t;
typedef _Atomic uintmax_t          atomic_uintmax_t;

#define ATOMIC_BOOL_LOCK_FREE     2
#define ATOMIC_CHAR_LOCK_FREE     2
#define ATOMIC_CHAR16_T_LOCK_FREE 2
#define ATOMIC_CHAR32_T_LOCK_FREE 2
#define ATOMIC_WCHAR_T_LOCK_FREE  2
#define ATOMIC_SHORT_LOCK_FREE    2
#define ATOMIC_INT_LOCK_FREE      2
#define ATOMIC_LONG_LOCK_FREE     2
#define ATOMIC_LLONG_LOCK_FREE    2
#define ATOMIC_POINTER_LOCK_FREE  2

typedef struct { unsigned char __flag; } atomic_flag;
#define ATOMIC_FLAG_INIT { 0 }
#define ATOMIC_VAR_INIT(val) (val)
#define kill_dependency(y) (y)
#define atomic_init(obj, val) atomic_store_explicit(obj, val, memory_order_relaxed)
#define atomic_is_lock_free(obj) __atomic_is_lock_free(sizeof(*(obj)), (obj))

#define atomic_thread_fence(order) __atomic_thread_fence(order)
#define atomic_signal_fence(order) __atomic_signal_fence(order)

#define atomic_load_explicit(obj, order) __atomic_load_n(obj, order)
#define atomic_load(obj) __atomic_load_n(obj, memory_order_seq_cst)
#define atomic_store_explicit(obj, val, order) __atomic_store_n(obj, val, order)
#define atomic_store(obj, val) __atomic_store_n(obj, val, memory_order_seq_cst)
#define atomic_exchange_explicit(obj, val, order) __atomic_exchange_n(obj, val, order)
#define atomic_exchange(obj, val) __atomic_exchange_n(obj, val, memory_order_seq_cst)

#define atomic_compare_exchange_strong_explicit(obj, exp, des, s, f) __atomic_compare_exchange_n(obj, exp, des, 0, s, f)
#define atomic_compare_exchange_strong(obj, exp, des) __atomic_compare_exchange_n(obj, exp, des, 0, memory_order_seq_cst, memory_order_seq_cst)
#define atomic_compare_exchange_weak_explicit(obj, exp, des, s, f) __atomic_compare_exchange_n(obj, exp, des, 1, s, f)
#define atomic_compare_exchange_weak(obj, exp, des) __atomic_compare_exchange_n(obj, exp, des, 1, memory_order_seq_cst, memory_order_seq_cst)

#define atomic_fetch_add_explicit(obj, arg, order) __atomic_fetch_add(obj, arg, order)
#define atomic_fetch_add(obj, arg) __atomic_fetch_add(obj, arg, memory_order_seq_cst)
#define atomic_fetch_sub_explicit(obj, arg, order) __atomic_fetch_sub(obj, arg, order)
#define atomic_fetch_sub(obj, arg) __atomic_fetch_sub(obj, arg, memory_order_seq_cst)
#define atomic_fetch_or_explicit(obj, arg, order) __atomic_fetch_or(obj, arg, order)
#define atomic_fetch_or(obj, arg) __atomic_fetch_or(obj, arg, memory_order_seq_cst)
#define atomic_fetch_xor_explicit(obj, arg, order) __atomic_fetch_xor(obj, arg, order)
#define atomic_fetch_xor(obj, arg) __atomic_fetch_xor(obj, arg, memory_order_seq_cst)
#define atomic_fetch_and_explicit(obj, arg, order) __atomic_fetch_and(obj, arg, order)
#define atomic_fetch_and(obj, arg) __atomic_fetch_and(obj, arg, memory_order_seq_cst)

#define atomic_flag_test_and_set_explicit(obj, order) __atomic_test_and_set(&(obj)->__flag, order)
#define atomic_flag_test_and_set(obj) __atomic_test_and_set(&(obj)->__flag, memory_order_seq_cst)
#define atomic_flag_clear_explicit(obj, order) __atomic_clear(&(obj)->__flag, order)
#define atomic_flag_clear(obj) __atomic_clear(&(obj)->__flag, memory_order_seq_cst)

#endif
