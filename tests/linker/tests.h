#include <wchar.h>
int other_tls(void); long *other_common(void); int (*other_ifunc(void))(int); const wchar_t *other_wide(void);
const char *other_string(int); int big_aligned_ok(void); void *other_puts(void); int other_grouped(void); int from_archive(void);
// One copy of this function per file, in a COMDAT group: only one may survive.
#define GROUPED __asm__(".section .text.grouped,\"axG\",@progbits,grouped,comdat\n.weak grouped\n.type grouped,@function\ngrouped:\n.cfi_startproc\n mov grouped_value(%rip), %eax\n ret\n.cfi_endproc\n.size grouped, .-grouped\n" \
    ".section .rodata.grouped,\"aG\",@progbits,grouped,comdat\n.type grouped_value,@object\ngrouped_value: .long 77\n.text\n")
int grouped(void);
