.option norvc
.option norelax

.section .text.start,"ax",@progbits
.globl _start
_start:
	li sp, 0x1400
	li s0, 0x10000000
	li s1, 0x20000000
	li s2, 0x30000000

	la t2, matrix_a
	la t3, matrix_b
	li t0, 0
	li t4, 16
initialize_matrices:
	addi t1, t0, 1
	sb t1, 0(t2)
	sb t1, 0(t3)
	addi t2, t2, 1
	addi t3, t3, 1
	addi t0, t0, 1
	blt t0, t4, initialize_matrices

	la s9, matrix_a
	la s10, matrix_b
	la s11, matrix_c
	rdcycle s3
	li s5, 0

gemm_i:
	li s6, 0
gemm_j:
	slli t0, s5, 2
	add t0, s9, t0
	lbu t1, 0(t0)
	lbu t2, 1(t0)
	lbu t3, 2(t0)
	lbu t4, 3(t0)
	slli t2, t2, 8
	slli t3, t3, 16
	slli t4, t4, 24
	or t1, t1, t2
	or t1, t1, t3
	or t1, t1, t4
	sw t1, 0(s2)

	add t0, s10, s6
	lbu t1, 0(t0)
	lbu t2, 4(t0)
	lbu t3, 8(t0)
	lbu t4, 12(t0)
	slli t2, t2, 8
	slli t3, t3, 16
	slli t4, t4, 24
	or t1, t1, t2
	or t1, t1, t3
	or t1, t1, t4
	sw t1, 4(s2)

	li t0, 1
	sw t0, 8(s2)
mac4_wait:
	lw t0, 12(s2)
	andi t0, t0, 1
	beqz t0, mac4_wait

	lw t0, 16(s2)
	slli t1, s5, 2
	add t1, t1, s6
	slli t1, t1, 2
	add t1, s11, t1
	sw t0, 0(t1)

	addi s6, s6, 1
	li t0, 4
	blt s6, t0, gemm_j

	addi s5, s5, 1
	li t0, 4
	blt s5, t0, gemm_i

	rdcycle s4
	sub s4, s4, s3

	la t0, matrix_c
	li t1, 16
	li s7, 0
checksum_loop:
	lw t2, 0(t0)
	add s7, s7, t2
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
	mv t0, s4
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
	mv t0, s7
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

.section .rodata,"a",@progbits
cycle_prefix:
	.asciz "RV32I DOT4 CYCLES=0x"
sum_prefix:
	.asciz " SUM=0x"

.section .bss,"aw",@nobits
.balign 4
matrix_a:
	.space 16
matrix_b:
	.space 16
matrix_c:
	.space 64
