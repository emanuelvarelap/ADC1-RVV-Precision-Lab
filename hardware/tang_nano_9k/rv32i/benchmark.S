.option norvc
.option norelax

.section .text.start,"ax",@progbits
.globl _start
_start:
	li sp, 0x1400
	li s0, 0x10000000
	li s1, 0x20000000

	la t0, matrix_a
	li t1, 1
	sw t1, 0(t0)
	li t1, 2
	sw t1, 4(t0)
	li t1, 3
	sw t1, 8(t0)
	li t1, 4
	sw t1, 12(t0)

	la t0, matrix_b
	li t1, 5
	sw t1, 0(t0)
	li t1, 6
	sw t1, 4(t0)
	li t1, 7
	sw t1, 8(t0)
	li t1, 8
	sw t1, 12(t0)

	la s9, matrix_a
	la s10, matrix_b
	la s11, matrix_c
	rdcycle s2
	li s5, 0

gemm_i:
	li s6, 0
gemm_j:
	li s7, 0
	li s8, 0
gemm_k:
	slli t0, s5, 1
	add t0, t0, s7
	slli t0, t0, 2
	add t0, s9, t0
	lw a0, 0(t0)

	slli t1, s7, 1
	add t1, t1, s6
	slli t1, t1, 2
	add t1, s10, t1
	lw a1, 0(t1)
	call multiply_u32
	add s8, s8, a0

	addi s7, s7, 1
	li t0, 2
	blt s7, t0, gemm_k

	slli t0, s5, 1
	add t0, t0, s6
	slli t0, t0, 2
	add t0, s11, t0
	sw s8, 0(t0)

	addi s6, s6, 1
	li t0, 2
	blt s6, t0, gemm_j

	addi s5, s5, 1
	li t0, 2
	blt s5, t0, gemm_i

	rdcycle s3
	sub s3, s3, s2

	la t0, matrix_c
	li t1, 4
	li s4, 0
checksum_loop:
	lw t2, 0(t0)
	add s4, s4, t2
	addi t0, t0, 4
	addi t1, t1, -1
	bnez t1, checksum_loop

	li t0, 0x15
	sw t0, 0(s1)
	la t0, cycle_prefix
print_cycle_prefix:
	lbu t1, 0(t0)
	beqz t1, print_cycle_count
	sw t1, 0(s0)
	addi t0, t0, 1
	j print_cycle_prefix

print_cycle_count:
	mv t0, s3
	li t1, 8
cycle_digit_loop:
	srli t2, t0, 28
	andi t2, t2, 15
	li t3, 10
	bltu t2, t3, cycle_numeric_digit
	addi t2, t2, 55
	j cycle_write_digit
cycle_numeric_digit:
	addi t2, t2, 48
cycle_write_digit:
	sw t2, 0(s0)
	slli t0, t0, 4
	addi t1, t1, -1
	bnez t1, cycle_digit_loop

	la t0, sum_prefix
print_sum_prefix:
	lbu t1, 0(t0)
	beqz t1, print_checksum
	sw t1, 0(s0)
	addi t0, t0, 1
	j print_sum_prefix

print_checksum:
	mv t0, s4
	li t1, 8
sum_digit_loop:
	srli t2, t0, 28
	andi t2, t2, 15
	li t3, 10
	bltu t2, t3, sum_numeric_digit
	addi t2, t2, 55
	j sum_write_digit
sum_numeric_digit:
	addi t2, t2, 48
sum_write_digit:
	sw t2, 0(s0)
	slli t0, t0, 4
	addi t1, t1, -1
	bnez t1, sum_digit_loop

	li t0, 10
	sw t0, 0(s0)
halt:
	j halt

multiply_u32:
	li a2, 0
multiply_loop:
	andi a3, a1, 1
	beqz a3, multiply_shift
	add a2, a2, a0
multiply_shift:
	slli a0, a0, 1
	srli a1, a1, 1
	bnez a1, multiply_loop
	mv a0, a2
	ret

.section .rodata,"a",@progbits
cycle_prefix:
	.asciz "RV32I GEMM 2x2 CYCLES=0x"
sum_prefix:
	.asciz " SUM=0x"

.section .bss,"aw",@nobits
.balign 4
matrix_a:
	.space 16
matrix_b:
	.space 16
matrix_c:
	.space 16
