.option norvc
.option norelax

.section .text.start,"ax",@progbits
.globl _start
_start:
	li sp, 0x1400
	li s0, 0x10000000
	li s1, 0x20000000

	la t2, array_a
	la t3, array_b
	li t0, 32
	li t1, 0
init_loop:
	addi t4, t1, 1
	slli t5, t1, 1
	addi t5, t5, 3
	slli t6, t1, 2
	add a0, t2, t6
	sw t4, 0(a0)
	add a0, t3, t6
	sw t5, 0(a0)
	addi t1, t1, 1
	addi t0, t0, -1
	bnez t0, init_loop

	la t0, array_a
	la t1, array_b
	la t2, array_out
	li t3, 32
	rdcycle s2
kernel_loop:
	lw t4, 0(t0)
	lw t5, 0(t1)
	add t6, t4, t5
	sw t6, 0(t2)
	addi t0, t0, 4
	addi t1, t1, 4
	addi t2, t2, 4
	addi t3, t3, -1
	bnez t3, kernel_loop
	rdcycle s3
	sub s3, s3, s2

	la t0, array_out
	li t1, 32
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

.section .rodata,"a",@progbits
cycle_prefix:
	.asciz "RV32I ADD N=32 CYCLES=0x"
sum_prefix:
	.asciz " SUM=0x"

.section .bss,"aw",@nobits
.balign 4
array_a:
	.space 128
array_b:
	.space 128
array_out:
	.space 128
