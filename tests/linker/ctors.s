# Old-style constructor lists: .ctors runs backwards, .init_array forwards.
.globl main, order
.text
c1: movb $'1', %al; jmp add
c2: movb $'2', %al; jmp add
c3: movb $'3', %al
add: movq pos(%rip), %rcx; leaq order(%rip), %rdx; movb %al, (%rdx,%rcx); incq pos(%rip); ret
main: subq $8, %rsp; leaq order(%rip), %rdi; call puts@PLT; xorl %eax, %eax; addq $8, %rsp; ret
.section .ctors,"aw",@progbits
.quad c1, c2, c3
.data
pos: .quad 0
order: .zero 8
.section .note.GNU-stack,"",@progbits
