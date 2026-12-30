/* Where cleanup may stand in a declaration. GLib's macros put it first. */
#include <stdio.h>
static void bye(int *p) { printf("bye %d\n", *p); }
#define A __attribute__((cleanup(bye)))
static void first(void) { A int x = 1; puts("first"); }
static void after_type(void) { int A x = 2; puts("after type"); }
static void after_name(void) { int x A = 3; puts("after name"); }
static void two(void) { A int x = 4, y = 5; puts("two"); }
static void after_statement(void) { puts("after statement"); A int x = 6; }
static void in_block(void) { { A int x = 7; } puts("in block"); }
static int returns(void) { A int x = 8; return x; }
static void uninit(int k) { A int x; x = k; }
static void unused_attr(void) { A __attribute__((unused)) int x = 10; }
static void mixed(void) { __attribute__((unused)) int x A = 11; }
static void in_for(void) { for (A int i = 12; i < 13; i++) puts("in for"); }
static void cst(void) { A const int x = 14; puts("const"); }
int main(void) {
    first(); after_type(); after_name(); two(); after_statement(); in_block();
    returns(); uninit(9); unused_attr(); mixed(); in_for(); cst();
    return 0;
}
