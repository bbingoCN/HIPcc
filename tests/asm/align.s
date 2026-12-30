# Alignment and jumps whose length depends on each other
	.text
	.irp n, 1,2,3,4,5,6,7,8,9,10,11,12,13,22,25,31
	.balign 64 ; .rept 64-\n ; ret ; .endr
	.endr
	.balign 64 ; ret ; .balign 256 ; ret ; .balign 1024 ; ret ; .balign 128, 0xcc ; ret ; .p2align 4,,3 ; .p2align 4,,15 ; ret ; .balign 16, 0x90
	.long 1 ; .p2align 4 ; .byte 0xc3 ; .p2align 3 ; ret
1:	.set k, 0
	.rept 60
	je 2f ; jmp 1b ; .p2align 4,,7 ; jne 3f
	.skip k*5 % 61
	.set k, k+1
	.endr
2:	.skip 90, 0x90
	jmp 2b ; jmp 3f ; .skip (3f-4f)/2, 0x90
4:	.skip 40
3:	.skip -(((6f-5f)-(8f-7f)) > 0) * ((6f-5f)-(8f-7f)), 0x90
5:	nop ; nop ; nop ; call far
6:
7:	nop
8:	.org 8b+32
	{disp32} jmp 1f ; 1: jne,pt 1f ; je,pn 1f ; 1:
	.section .far, "ax"
far:	jmp 8b
