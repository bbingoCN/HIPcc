/* Assembly with C macros: what is different from C is that `$', `#' and line ends keep their meaning */
#include "preprocessed.h"
# 7/12-bit rotations, or anything else that isn't a directive, is a comment. Don't mind the quote.
#define LIMIT 0x20
#define ARG %rdi
#define OFF 8
#define GLUE(a, b) a##b
#ifndef __ASSEMBLER__
#error "assembly without __ASSEMBLER__"
#endif
	.text
ENTRY(func)
	cmpq	$LIMIT, ARG		# don't
	movq	$-OFF, %rax
	movq	OFF(ARG), %rax
	movq	OFF*2 (ARG,%rcx,8), GLUE(%r, ax)
	WRAP("nop; nop", \
	     "xorl %eax, %eax", \
	     LIMIT)
	jmp	1f
1:	RETURN
END(func)
	.ascii	"$LIMIT // stays"	// gone
#if 0
don't
#endif
