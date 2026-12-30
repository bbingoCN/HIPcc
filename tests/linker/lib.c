// Shared library with symbol versions; talks to the program in both directions.
#include <stdio.h>
#include <string.h>
int lib_old(void) { return 1; }
int lib_new(void) { return 2; }
__asm__(".symver lib_old, versioned@V1\n.symver lib_new, versioned@@V2");
int lib_value = 100; extern int lib_alias __attribute__((alias("lib_value")));
char lib_text[24] = "library text";
__thread int lib_tls = 50;
extern int program_value; int program_callback(int);
int replaced(void) { return 1; }
int lib_replaced(void) { return replaced(); }
int lib_check(int *v, int *t) { return v == &lib_value && t == &lib_tls && lib_alias == lib_value; }
int lib_call(void) { return program_callback(program_value); }
void *lib_function(void) { return (void *)lib_call; }
