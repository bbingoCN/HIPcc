# 32-bit object, as with -m32 and -m16
	.code16
	.globl start, ext
start:	cli
	movw %cs, %ax
	ljmpw $0, $1f
1:	movl $data, %esi
	lidtl idt
	lgdtl gdt+4
	jmp far
	call ext
	movw $data, %bx
	.word data - start, start
far:	.code32
	movl ext, %eax
	pushl $data+8
	call ext
	jmp ext
	ret
	.section .data
data:	.long start, ext, . - data, 0x1234
	.long ext - .
idt:	.byte 1
gdt:	.short 2
	.set four, 4
	.long four
