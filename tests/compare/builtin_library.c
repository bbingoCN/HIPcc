/* Every library function also exists as __builtin_<name>. __builtin_strlen, _memcpy, _memset and _memmove work already. */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
int main(void) {
    char b[16];
    printf("%d %d %s %c\n", __builtin_strcmp("a", "b") < 0, __builtin_strncmp("ab", "ac", 1), __builtin_strchr("abc", 'b'), *(__builtin_stpcpy(b, "xy") - 1));
    __builtin_sprintf(b, "%d", 42); __builtin_puts(b); __builtin_printf("%d %ld\n", __builtin_abs(-3), __builtin_labs(-4L));
    __builtin_free(__builtin_malloc(3)); printf("%d\n", __builtin_toupper('a'));
    printf("%d %d %d %d\n", __builtin_parity(7), __builtin_parityl(3L), __builtin_clrsb(1), *(int *)__builtin_assume_aligned("\1\0\0", 1));
    printf("%d %d %d\n", (int)__builtin_expect_with_probability(5, 1, 0.5), (int)__builtin_object_size(b, 0), __builtin_LINE());
    int r; long lr; int o = __builtin_sadd_overflow(2147483647, 1, &r), p = __builtin_smull_overflow(3L, 4L, &lr); printf("%d %d %d\n", o, p, (int)lr);
    long l = 3000000000L; int k; printf("%d\n", __builtin_add_overflow(l, 1, &k));
    return 0;
}
