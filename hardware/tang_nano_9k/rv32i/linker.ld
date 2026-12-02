OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
	ROM (rx) : ORIGIN = 0x00000000, LENGTH = 1K
	RAM (rw) : ORIGIN = 0x00001000, LENGTH = 1K
}

SECTIONS
{
	.text :
	{
		KEEP(*(.text.start))
		*(.text*)
		*(.rodata*)
	} > ROM

	.bss (NOLOAD) :
	{
		*(.bss*)
		*(COMMON)
	} > RAM

	/DISCARD/ :
	{
		*(.comment*)
		*(.riscv.attributes*)
	}
}
