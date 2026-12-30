/* A struct in an inner block replaces the outer one of that name for good, silently. */
#include <stdio.h>
struct tc { double d[5]; };
static int d(void) { struct tc g; int r = sizeof g; { struct tc { short s; }; r = r * 100 + sizeof(struct tc); } return r * 100 + sizeof(struct tc); }
int main(void) { printf("%d\n", d()); return 0; }
