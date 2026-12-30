# 32-bit and 16-bit code, as in boot loaders
	.code32
	mov $sym, %eax ; mov sym, %eax ; mov %ebx, sym ; mov sym(,%eax,4), %ecx ; push $1 ; push %eax ; pushl $0x1000 ; popl %ecx ; inc %eax ; dec %cx ; push %ds ; pop %es ; pushf ; popfl
	call sym ; jmp sym ; jne sym ; ljmp $8, $sym ; ljmpl *(%eax) ; lret ; iret ; iretl ; retl ; leave ; pusha ; popal ; lgdt (%eax) ; mov %eax, %cr0 ; mov %cr4, %eax ; mov (%bx,%si), %al
	movw %ax, %ds ; mov $0x10, %ax ; movl %esp, 4(%ebp,%eax,8) ; lss (%eax), %esp ; les (%eax), %ecx ; int $0x80 ; into ; daa ; aam ; bound %eax, (%ecx) ; arpl %ax, %bx ; jecxz 1f ; jcxz 1f ; loop 1f ; 1: jmp *%eax ; call *(%eax) ; sysexit ; sysret ; cpuid ; rdmsr ; wrmsr ; cwtl ; cltd ; cbtw ; movsl ; rep stosl ; xor %ax, %ax
	vaddps %ymm1, %ymm2, %ymm3 ; movdqu 16(%esi), %xmm1 ; pinsrd $1, %eax, %xmm2 ; bswap %eax ; cmovne %eax, %ebx ; sete %al
	.code16
	mov $sym, %ax ; movl $sym, %eax ; mov sym, %ax ; mov (%bx), %ax ; mov 4(%bp), %ax ; mov (%bx,%si), %ax ; mov 300(%di), %eax ; movl (%eax), %ebx ; mov %ax, %ds ; mov %ds, %ax
	push $1 ; pushl $1 ; push %ax ; pushl %eax ; pushw %ds ; pushf ; pushfl ; popfl ; ret ; retl ; lret ; lretl ; iret ; call sym ; calll sym ; jmp sym ; je sym ; ljmp $8, $sym ; ljmpl $8, $sym ; jmp *%ax ; jmpl *%eax ; int $0x10
	inc %ax ; incl %eax ; add $1, %ax ; add $0x1234, %ax ; add $0x12345678, %eax ; cwtl ; cwtd ; cltd ; movsw ; rep movsl ; lgdtl sym ; lidtw (%di) ; mov %cr0, %eax ; mov %eax, %cr0 ; hlt ; cli ; lodsb ; data32 lret ; jcxz 1f ; jecxz 1f ; 1: jmp 1b ; cs movb (%si), %al
	.code64
	mov $sym, %rax
