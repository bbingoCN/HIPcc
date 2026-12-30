/* Two functions with a local struct of the same name: one of them sees the other one's members. */
#include <stdio.h>
static int a(void) { struct tc { int in; int out; }; static const struct tc t[] = { { 1, 2 }, { 3, 4 } }; return t[1].out; }
static int b(void) { struct tc { const char *pattern; const char *string; int result; }; static const struct tc t[] = { { "p", "s", 5 }, { "q", "t", 6 } }; return t[1].result + t[1].pattern[0] + t[0].string[0]; }
int main(void) { printf("%d\n", a() + b()); return 0; }
