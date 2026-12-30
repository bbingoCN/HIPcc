// Checks what the linker has to get right, from inside the linked program. Built in
// several ways (PIE, fixed address, static); prints one line per check.
#define _GNU_SOURCE
#include <errno.h>
#include <locale.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <wchar.h>
#include "tests.h"

static __thread int tls_static = 5;
static __thread char tls_zero[100];
__thread int tls_global = 7;
extern __thread int tls_other;                          // other.c
extern __thread long tls_align __attribute__((aligned(64)));
int common_int; char common_big[1000]; long common_shared;  // also in other.c with another size
extern int missing_function(void) __attribute__((weak));
extern int missing_variable __attribute__((weak));
int weak_choice(void) __attribute__((weak));
int weak_choice(void) { return 1; }                     // other.c has the strong one
int order[8], n_order;

__attribute__((constructor(200))) static void c200(void) { order[n_order++] = 200; }
__attribute__((constructor(101))) static void c101(void) { order[n_order++] = 101; }
__attribute__((constructor)) static void cplain(void) { order[n_order++] = 1; }
__attribute__((destructor)) static void dplain(void) { puts("destructor"); fflush(stdout); }

static int impl_a(int x) { return x + 1; }
static int impl_b(int x) { return x + 2; }
static int (*pick(void))(int) { return impl_b; }
static int (*pick_a(void))(int) { return impl_a; }
int ifunc_global(int) __attribute__((ifunc("pick")));
static int ifunc_static(int) __attribute__((ifunc("pick_a")));
int (*ifunc_pointer)(int) = ifunc_global;

struct item { const char *name; int value; };
#define ITEM(n, v) static const struct item item_##n __attribute__((section("items"), used)) = {#n, v}
ITEM(one, 1); ITEM(two, 2); ITEM(three, 3);
extern const struct item __start_items[], __stop_items[];
extern char __ehdr_start[], _end[], _edata[], _etext[], __bss_start[];
static const char *const words[] = {"alpha", "beta", "tail of a long string", "a long string"};
void *const relro_pointer = (void *)&common_int;
static int zero[10000]; static int data[3] = {1, 2, 3};

static void *thread(void *p) {
    tls_static += 10; tls_global += 20; tls_other += 30; tls_zero[99] = 1;
    printf("thread tls %d %d %d %d align %d\n", tls_static, tls_global, tls_other, tls_zero[99], (int)((unsigned long)&tls_align % 64));
    return p;
}
static int compare(const void *a, const void *b) { return *(const int *)a - *(const int *)b; }

int main(int argc, char **argv) {
    printf("args %d\n", argc);
    printf("tls %d %d %d %d align %d %ld\n", tls_static, tls_global, tls_other, tls_zero[5], (int)((unsigned long)&tls_align % 64), tls_align);
    pthread_t t; pthread_create(&t, 0, thread, 0); pthread_join(t, 0);
    printf("tls after %d %d %d via other %d\n", tls_static, tls_global, tls_other, other_tls());
    printf("common %d %d %ld same %d\n", common_int, common_big[999], common_shared, &common_shared == other_common());
    printf("weak %d %d choice %d\n", missing_function ? 1 : 0, &missing_variable ? 1 : 0, weak_choice());
    printf("order"); for (int i = 0; i < n_order; i++) printf(" %d", order[i]); printf("\n");
    printf("ifunc %d %d %d same %d %d\n", ifunc_global(1), ifunc_static(1), ifunc_pointer(1), ifunc_pointer == ifunc_global, other_ifunc() == ifunc_global);
    int sum = 0, n = 0; for (const struct item *i = __start_items; i < __stop_items; i++) { sum += i->value; n += strlen(i->name); }
    printf("items %d %d\n", sum, n);
    printf("marks %d %d %d\n", !memcmp(__ehdr_start, "\177ELF", 4), _end >= __bss_start && __bss_start >= _edata, (char *)main < _etext);
    printf("words %s %s %s %s %ls %ls\n", words[0], words[1], words[2], words[3], L"wide", other_wide());
    printf("strings %s %s\n", other_string(0), other_string(1));
    printf("data %d %d %d %d\n", data[1], zero[9999], relro_pointer == &common_int, big_aligned_ok());
    // Copy relocations and function addresses, when the C library is shared.
    fprintf(stdout, "environ %d\n", environ && getenv("PATH") != NULL && environ == __environ);
    setenv("LINK_TEST", "yes", 1); printf("setenv %s\n", getenv("LINK_TEST"));
    printf("puts same %d\n", (void *)puts == other_puts());
    int v[5] = {4, 2, 5, 1, 3}; qsort(v, 5, sizeof *v, compare); printf("qsort %d%d%d%d%d\n", v[0], v[1], v[2], v[3], v[4]);
    printf("libm %.6f %.6f\n", sin(argc + 0.5), pow(argc + 1.5, 2.5));
    errno = 0; printf("errno %d %s\n", close(-1), strerror(errno));
    printf("memcpy %s\n", (char *)memcpy(malloc(8), "copied", 7));
    printf("locale %s\n", setlocale(LC_ALL, "C"));
    printf("group %d %d\n", grouped(), other_grouped());
    printf("archive %d\n", from_archive());
    return 0;
}
