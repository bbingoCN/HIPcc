#include <stdio.h>
#include "tests.h"
__thread int tls_other = 9;
__thread long tls_align __attribute__((aligned(64))) = 11;
static __thread int tls_local_a = 1, tls_local_b = 2;   // local-dynamic model with -fPIC
extern __thread int tls_global;
long common_shared; int ifunc_global(int);
int weak_choice(void) { return 2; }
int other_tls(void) { return tls_other * 100 + tls_global + ++tls_local_a + tls_local_b; }
long *other_common(void) { return &common_shared; }
int (*other_ifunc(void))(int) { return ifunc_global; }
const wchar_t *other_wide(void) { return L"wide"; }
const char *other_string(int i) { return i ? "a long string" : "beta"; }
static double big[4] __attribute__((aligned(4096))) = {1, 2, 3, 4};
int big_aligned_ok(void) { return (unsigned long)big % 4096 == 0 && big[3] == 4; }
void *other_puts(void) { return (void *)puts; }
GROUPED;
int other_grouped(void) { return grouped(); }
