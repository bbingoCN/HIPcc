/* The classification builtins behind math.h's isnan(), isfinite() and others once __GNUC__ is defined. */
#include <stdio.h>
#include <math.h>
static void c(double d) { printf("%d %d %d %d %d %d\n", !!__builtin_isnan(d), !!__builtin_isfinite(d), __builtin_isinf_sign(d), !!__builtin_isnormal(d), !!__builtin_signbit(d), __builtin_fpclassify(1, 2, 3, 4, 5, d)); }
static void f(float d) { printf("%d %d %d %d\n", !!isnan(d), !!isfinite(d), !!isinf(d), !!signbit(d)); }
int main(void) {
    double v[] = { 0.0, -0.0, 1.5, -2.5, 1e-310, INFINITY, -INFINITY, NAN };
    for (int i = 0; i < 8; i++) { c(v[i]); f((float)v[i]); }
    long double l = -1.0L / 0.0L; printf("%d %d %d\n", !!isinf(l), !!isnan(l), !!signbit(l));
    printf("%d %d %d\n", isgreater(1.0, 2.0), isless(1.0, NAN), !!isunordered(1.0, NAN));
    printf("%g %g %g %g\n", __builtin_fabs(-1.5), __builtin_sqrt(16.0), __builtin_copysign(2.0, -1.0), __builtin_floor(-2.5));
    printf("%g %g %g\n", (double)__builtin_huge_valf(), (double)__builtin_inff(), (double)__builtin_fmaxf(1.f, 2.f));
    return 0;
}
