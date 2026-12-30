/* _GNU_SOURCE and __GNUC__ make math.h use _Float128: an unknown type name in a typedef becomes a variable, defined in every object. */
#include <stdio.h>
typedef _Float128 _Float128_t;
typedef __float128 other_t;
extern _Float128 not_used(_Float128 __x) __attribute__((__nothrow__));
int main(void) { other_t x = 1.5; _Float128_t y = x * 2; printf("%d %d %g\n", (int)sizeof(_Float128_t), (int)sizeof x, (double)y); return 0; }
