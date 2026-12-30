# Macros, repetition and conditions
	.macro plain a b=2, c
	.ascii "[\a|\b|\c]"
	.endm
	.macro strict a:req, rest:vararg
	.ascii "{\a|\rest|\@}"
	.endm
	.macro nested x
	plain \x\()_1 \x
	.ifc \x, stop
	.exitm
	.endif
	strict \x, q, 3
	.endm
	.macro count n
	.if \n
	.byte \n
	count (\n-1)
	.endif
	.endm
	.macro JMPS a, op=je
	\op 9f
	.rept \a
	nop
	.endr
9:
	.endm
	.macro inner_def name
	.macro \name\()_made v
	.long \v
	.endm
	.endm
	.data
	plain 1
	plain 1+2, 3 + 4, 5
	plain (1 + 2) 3 4
	plain "x y", z
	plain -1 -2 -3
	plain a=1 c=3
	plain a=1, c=9
	plain 1,,3
	plain , 2
	plain %rax -8(%rsp)
	plain $1 << 2, 3
	plain a*b c / d
	plain 1 ,2 , 3
	PLAIN 4
	strict 1, 2, 3
	strict 1 2 3 ,4
	strict x
	nested go
	nested stop
	count 5
	inner_def foo
	foo_made 17
	.irp r, a, b c,,d
	.ascii "<\r>"
	.endr
	.irp r
	.ascii "<\r>"
	.endr
	.irpc ch, xyz
	.ascii "(\ch)"
	.endr
	.irp i, 0, 1, 2 ; .irp j, 5, 6 ; .byte \i*10+\j ; .endr ; .endr
	.set i, 0
	.rept 4 ; .byte i ; .set i, i+1 ; .endr
	.rept 0 ; .err ; .endr
	.if 0 ; .err ; .elseif 1 ; .byte 1 ; .elseif 1 ; .err ; .else ; .err ; .endif
	.if 0
	.if 1
	.err
	.else
	.err
	.endif
	.else
	.byte 2
	.endif
	.ifc a b, a b ; .byte 3 ; .endif
	.ifnc "a", a ; .byte 4 ; .endif
	.ifeqs "a","a" ; .byte 5 ; .endif
	.ifb ; .byte 6 ; .endif
	.ifnb x ; .byte 7 ; .endif
	.ifdef not_there ; .err ; .endif
	.ifndef not_there ; .byte 8 ; .endif
	.ifdef i ; .byte 9 ; .endif
	.ifge 0 ; .byte 10 ; .endif
	.iflt 0-1 ; .byte 11 ; .endif
	.if %rax == %rax ; .byte 12 ; .endif
	.if %rax == %rbx ; .err ; .endif
	.purgem plain
	.macro plain
	.byte 13
	.endm
	plain
	.text
	JMPS 100
	JMPS 130
	JMPS 130, jmp
	.set ptr, %rdi
	.set same, ptr
	movq (ptr,%rax,2), %rcx
	addq $1, same
	.set vec, %xmm3
	paddd vec, vec
