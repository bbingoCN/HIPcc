# Data, strings, numbers and expressions
	.data
	.byte 1, -1, 0x7f, 'a', '\n', '", 0b101, 017, 1+2<<3, 1|2+4, 3==3, 3!=3, 5&&3, 5||0, !5, ~1
	.word 0x1234, -2 ; .short 7
	.hword 1; .2byte 2; .value 3
	.long -1>>60, -7/2, -7%3, 6-2-1, 1<2, 2>=2, 7&3==3, (1+2)*3, 3!1, 8^1
	.int 5; .4byte 6
	.quad 0x123456789abcdef0, -1, sym, sym+8, sym-4
	.8byte 1
	.octa 0x0123456789abcdef0011223344556677, 5, -1
	.ascii "a\tb\x41\101\\\"\n", "second" "third"
	.asciz "a", "b"
	.string "semi;colon # and hash /* no comment */"
	.string16 "wide"
	.base64 "AAECAwQF/+8="
	.float 1.5, -0.25; .single 0f2.5
	.double 3.141592653589793, 1e300
	.tfloat 1.1
	.fill 3, 2, 0x4142; .fill 2, 8, 0x4142434445464748; .fill 3
	.zero 5; .skip 3, 0x55; .space 2
	.uleb128 0, 127, 128, 624485, lab2-lab1, sizeof_code
	.sleb128 0, -1, 63, 64, -64, -65, -123456, lab1-lab2
	.balign 8, 0xaa
	.p2align 5
	.byte 1
	.p2align 6,,10
	.byte 0 ; .balign 4 ; .byte 1, 2 ; .balignw 8, 0x1234
	.long 1 ; .balignl 16, 0x11223344
lab1:	.fill 200, 1, 7
lab2:	.long lab2-lab1, lab1-lab2, .-lab1, lab1-., (lab2-lab1)/2, -(lab2-lab1), (lab2-lab1) > 100
	.org lab2+64, 9
	.byte 2
	.set a, 5; b = a*2; .equ c, b+1; .equiv d, c<<1
	.long a, b, c, d
	.set a, 6; .long a
	a = 7
	.long a, late, late+1
	.set late, 99
	.set there, lab1+4
	.long there-lab1
	.quad there, there+1
	.dc.b 1; .dc.w 2; .dc.l 3
	.text
start:	nop
	jmp 1f
	.skip 200
1:	ret
	.set sizeof_code, .-start
	.section .rodata
	.byte (2f-1f) ; .if 1 ; .byte 3 ; .endif
1:	.skip 7
2:
	.bss
buf:	.skip 100
	.balign 32
	.zero 4
	.size buf, 100
	.type buf, @object
	.quad 0
	.ident "one"
	.ident "two"
