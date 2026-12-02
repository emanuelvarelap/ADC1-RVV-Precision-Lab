@echo off
setlocal
cd /d "%~dp0"
set "SOURCE=gemm_4x4.S"
if not "%~1"=="" set "SOURCE=%~1"

where riscv32-unknown-elf-as >nul 2>nul
if errorlevel 1 (
	echo RISC-V GNU Binutils are required. Install the riscv32-unknown-elf toolchain.
	exit /b 1
)
where riscv32-unknown-elf-ld >nul 2>nul
if errorlevel 1 (
	echo riscv32-unknown-elf-ld was not found.
	exit /b 1
)
where riscv32-unknown-elf-objcopy >nul 2>nul
if errorlevel 1 (
	echo riscv32-unknown-elf-objcopy was not found.
	exit /b 1
)
where py >nul 2>nul
if errorlevel 1 (
	echo Python 3 launcher is required to format the ROM image.
	exit /b 1
)

if not exist build mkdir build
riscv32-unknown-elf-as -march=rv32i_zicsr_zicntr -o build\benchmark.o "%SOURCE%"
if errorlevel 1 exit /b %errorlevel%

riscv32-unknown-elf-ld -m elf32lriscv --no-relax -T linker.ld -o build\benchmark.elf build\benchmark.o
if errorlevel 1 exit /b %errorlevel%

riscv32-unknown-elf-objcopy -O binary --only-section=.text build\benchmark.elf build\benchmark.bin
if errorlevel 1 exit /b %errorlevel%

py -3 bin_to_hex.py build\benchmark.bin firmware.hex
if errorlevel 1 exit /b %errorlevel%

riscv32-unknown-elf-size build\benchmark.elf
