# Symbols, sections and what is left to the linker
	.file "symbols.c"
	.globl glob, unused
	.weak weakling, weak_undefined
	.hidden hid ; .protected prot ; .internal intern
	.text
glob:	call glob ; call loc ; call weakling ; call und ; call und@PLT ; call und+4
	jmp glob ; jmp loc ; jmp weakling ; jmp und ; jne und ; jmp und+4 ; jne glob ; jmp .Lnear ; call 0x1000
loc:	mov glob(%rip), %eax ; mov loc(%rip), %eax ; mov .Lnear(%rip), %eax
	lea x@GOTPCREL(%rip), %rax ; mov x@GOTPCREL(%rip), %rax ; mov x@GOTPCREL(%rip), %r9d ; add x@GOTPCREL(%rip), %rax ; testl $1, x@GOTPCREL(%rip)
	call *x@GOTPCREL(%rip) ; jmp *x@GOTPCREL(%rip) ; push x@GOTPCREL(%rip)
	movl $loc, %eax ; movq $loc, %rax ; movabs $loc, %rax ; mov loc, %eax ; movabs loc, %eax ; push $loc ; movb $und, %al ; movw $und, %ax
	movl $1, und(%rip) ; movb $1, und(%rip) ; cmpw $1000, und+4(%rip) ; movl $und, und2(%rip) ; imul $5, und(%rip), %eax
	mov und(%rcx), %eax ; mov und(%ecx), %eax ; mov und(,%rax,8), %rax ; jmp *table(,%rax,8) ; call *und ; call *und(%rip)
	mov %fs:t@tpoff, %eax ; lea t@tpoff(%rax), %rax ; mov t@gottpoff(%rip), %rax ; lea t@tlsld(%rip), %rdi ; lea t@dtpoff(%rax), %rax
	data16 lea t@tlsgd(%rip), %rdi ; .word 0x6666 ; rex64 call __tls_get_addr@PLT
	lea t@tlsdesc(%rip), %rax ; call *t@tlscall(%rax)
	mov $und-., %eax ; mov $und-., %rax ; mov und@GOT(%rax), %eax ; movabs $und@GOTOFF, %rax ; movabs $_GLOBAL_OFFSET_TABLE_-., %rax ; lea _GLOBAL_OFFSET_TABLE_(%rip), %rax
	mov $und+0xffffffff80000000, %rax
	jrcxz .Lnear ; loop .Lnear
.Lnear:	ret
weakling: ret
hid:	ret
prot:	ret
intern:	ret
	.size glob, .-glob
	.size loc, .-loc
	.type glob, @function
	.type loc, %function
	.type weakling, "function"
	.data
table:	.quad glob, loc, und, .Lnear, .-table, und-., glob-loc
	.long glob-., loc-., und-., .Lnear-., und-table, und, loc
	.quad und@GOT, und@SIZE, t@dtpoff ; .long und@SIZE, und@PLT, und@GOTPCREL
	.byte und ; .word und ; .byte und-. ; .word und-.
	.set alias, glob ; .globl alias
	.set local_alias, loc+1
	.quad alias, local_alias
	.type tt, @function ; .long tt, .text, .data+3
	.comm common, 24, 8 ; .comm tiny, 1
	.lcomm lcommon, 16
	.local private ; .comm private, 4, 4
	.section .foo ; .byte 1
	.section .bar, "aw" ; .byte 2
	.pushsection .baz, "a", @progbits ; .long 3 ; .pushsection .bar ; .byte 4 ; .popsection ; .byte 5 ; .popsection
	.byte 6 ; .previous ; .byte 7 ; .previous ; .byte 8
	.section .str, "aMS", @progbits, 1
.Ls1:	.string "one"
.Ls2:	.string "two"
	.section .init_array, "aw" ; .quad loc
	.section .fini_array ; .quad loc
	.section .note.mine ; .long 4
	.section .tdata, "awT", @progbits ; t2: .long 5 ; .type t2, @object
	.section .tbss, "awT", @nobits ; .zero 4
	.section .text.unlikely, "ax" ; call glob ; jmp loc ; lea .Ls2(%rip), %rax ; lea .Ls1+1(%rip), %rax
	.section .data.rel ; .quad .Ls2
	.section .grouped, "axG", @progbits, sig, comdat ; .globl sig ; sig: ret
	.section .linked, "ao", @progbits, .text ; .long 1
	.section .numbered, "a", @0x70000001 ; .long 1
	.section .data..special, "a" ; .long 1
	.text 1 ; nop ; .text 0 ; ret ; .subsection 1 ; nop ; .previous
	.section .note.GNU-stack, "", @progbits
	.irp n, 1, 2, 3, 5, 8, 12, 24, 40 ; .comm com\n, \n ; .lcomm lcom\n, \n ; .endr
