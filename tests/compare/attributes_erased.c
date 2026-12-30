/* Without __GNUC__, glibc's sys/cdefs.h defines __attribute__(x) to nothing, so any libc header switches every
   attribute off: packed and aligned structs get another layout than the libraries' gcc-built code expects. */
#include <stdio.h>
#include <stddef.h>
struct __attribute__((packed)) p { char a; int b; short c; long d; };
struct q { char a; int b __attribute__((aligned(16))); };
struct h { unsigned char t; unsigned short v __attribute__((packed)); } ;
static int called;
__attribute__((constructor)) static void before(void) { called++; }
extern int missing(void) __attribute__((weak));
int main(void) {
    printf("%zu %zu %zu %zu\n", sizeof(struct p), offsetof(struct p, d), sizeof(struct q), offsetof(struct h, v));
    printf("%d %d\n", called, missing != NULL);
#ifdef __GNUC__
    puts("GNUC");
#endif
    return 0;
}
