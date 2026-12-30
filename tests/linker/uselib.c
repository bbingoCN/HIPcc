#include <stdio.h>
extern int lib_value, lib_alias; extern char lib_text[24]; extern __thread int lib_tls;
int versioned(void), versioned_old(void), lib_replaced(void), lib_check(int *, int *), lib_call(void); void *lib_function(void);
__asm__(".symver versioned_old, versioned@V1");
int program_value = 6;
int program_callback(int x) { return x * 7; }
int replaced(void) { return 2; }
int (*lib_pointer)(void) = lib_call; int *value_pointer = &lib_value;
int main(void) {
    printf("versions %d %d\n", versioned(), versioned_old());
    lib_value = 123; lib_tls = 60;
    printf("shared %d %d %s same %d %d\n", lib_value, lib_alias, lib_text, lib_check(&lib_value, &lib_tls), value_pointer == &lib_value);
    printf("callback %d replaced %d\n", lib_call(), lib_replaced());
    printf("pointer %d %d\n", lib_function() == (void *)lib_call, lib_pointer == lib_call);
    return 0;
}
