# Unwind tables
	.text
f:	.cfi_startproc
	.cfi_personality 0x9b, DW.ref.per
	.cfi_lsda 0x1b, .Llsda
	push %rbp ; .cfi_def_cfa_offset 16 ; .cfi_offset 6, -16
	mov %rsp, %rbp ; .cfi_def_cfa_register %rbp
	.skip 100 ; .cfi_remember_state ; pop %rbp ; .cfi_restore 6 ; .cfi_def_cfa 7, 8 ; ret
	.cfi_restore_state ; .skip 300 ; .cfi_offset %rbx, -24 ; .cfi_rel_offset %r12, 0
	.skip 70000 ; .cfi_adjust_cfa_offset 8 ; .cfi_undefined 9 ; .cfi_same_value %r13 ; .cfi_register %r14, %rax
	nop ; .cfi_escape 0x0f, 3, 0x77, 8, 6 ; .cfi_val_offset %r15, -32
	ret ; .cfi_endproc
g:	.cfi_startproc ; push %rbx ; .cfi_adjust_cfa_offset 8 ; .cfi_rel_offset %rbx, 0 ; pop %rbx ; .cfi_adjust_cfa_offset -8 ; ret ; .cfi_endproc
h:	.cfi_startproc simple ; .cfi_signal_frame ; .cfi_def_cfa %rsp, 0 ; .cfi_offset %rip, 0x10*-1 ; nop ; ret ; .cfi_endproc
i:	.cfi_startproc ; .cfi_def_cfa_offset 16 ; .cfi_offset 3, -16 ; ret ; .cfi_endproc
	.section .gcc_except_table, "a"
.Llsda:	.long 0
