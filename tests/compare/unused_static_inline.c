/* gcc -O0 already drops static inline functions that nothing uses; not_in_any_library must not be needed to link. */
#include <stdio.h>
extern void not_in_any_library(void);
static inline void unused(void) { not_in_any_library(); }
static __inline__ __attribute__((unused)) void unused2(void) { unused(); }
int main(void) { puts("ok"); return 0; }
