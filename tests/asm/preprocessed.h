#ifdef __ASSEMBLER__
#define ENTRY(name) .globl name; .type name, @function; name:
#define END(name) .size name, .-name
#define RETURN ret; int3
.macro wrap a, b, n
	\a
	\b
	.byte \n
.endm
#define WRAP(a, b, n) wrap a, b, (n + 1)
#endif
