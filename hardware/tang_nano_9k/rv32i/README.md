# RV32I baseline on Tang Nano 9K

This is the first FPGA CPU milestone for the Tang Nano 9K. It integrates
PicoRV32 configured for the RV32I base ISA (without compressed, multiply, or
divide instructions), plus the Zicntr 32-bit cycle counter, a ROM and RAM,
memory-mapped LEDs, and a 115200-baud UART transmitter.

PicoRV32 is third-party RTL under the ISC license. The upstream source and its
license are kept in `vendor/`; upstream revision:
`ef203c2b0a3fb793280f5114941416c425c5b461`.

## Memory map

| Address range | Function |
|---|---|
| `0x00000000`-`0x000003ff` | 1 KiB instruction ROM, loaded from `firmware.hex` |
| `0x00001000`-`0x000013ff` | 1 KiB data RAM |
| `0x10000000` | UART TX data; byte writes wait until the transmitter is idle |
| `0x10000004` | UART status; bit 0 is 1 when TX is idle |
| `0x20000000` | LED output register; the low six bits drive the board LEDs |
| `0x30000000` | MAC4 packed signed INT8 operand A |
| `0x30000004` | MAC4 packed signed INT8 operand B |
| `0x30000008` | MAC4 command; writing bit 0 as 1 starts one four-lane dot product |
| `0x3000000c` | MAC4 status; bit 0 is done and bit 1 is busy |
| `0x30000010` | MAC4 signed dot-product result, accumulated in INT32 |

The default benchmark multiplies two 4x4 matrices in RAM. Both inputs contain
the integers 1 through 16 in row-major order:

```text
A = [ 1  2  3  4]    B = [ 1  2  3  4]    C = A x B =
    [ 5  6  7  8]        [ 5  6  7  8]        [ 90 100 110 120]
    [ 9 10 11 12]        [ 9 10 11 12]        [202 228 254 280]
    [13 14 15 16]        [13 14 15 16]        [314 356 398 440]
                                               [426 484 542 600]
```

It uses a shift-and-add software multiply, keeping the processor RV32I-only;
no M or V instructions are enabled. `rdcycle` brackets the matrix kernel,
including its loop and software multiplication overhead but excluding matrix
initialization, checksum calculation, and UART output. The expected checksum
is `0x00001350`. Icarus simulation and the physical Tang Nano 9K both report
`11833` cycles (`0x00002E39`); the user observed the same count and checksum
in three consecutive FPGA runs. At 27 MHz, 11833 cycles are approximately
438.3 us. The previously measured 2x2 GEMM is preserved in `benchmark.S`
(1541 physical cycles and checksum `0x00000086`), and the 32-element
array-add workload is preserved in `array_add.S` (1218 physical cycles and
checksum `0x00000650`).

The LED pattern is `010101`. Pins are based on the verified basic tests in
`../BITACORA.md`. LEDs are active low. `BTN_ACTIVE` defaults to 0; change the
top-level parameter to 1 if the board's button is active high.

The CST leaves `IO_TYPE` unspecified for BTN1 and the LEDs so it does not
conflict with the board's Bank 3 voltage setting. The official Sipeed LED
example also omits `IO_TYPE` for its LED pins.

## Simulate

Install RISC-V GNU Binutils, Python 3, and Icarus Verilog (`iverilog` and
`vvp`), then run from PowerShell:

```powershell
.\run_test.cmd
```

The script assembles `gemm_4x4.S`, regenerates `firmware.hex`, and runs the
testbench. The testbench checks the UART framing, cycle count, checksum,
every matrix output, LED output, and that the CPU does not trap. The
simulation requires this folder as its working directory because the ROM is
initialized from `firmware.hex`. To regenerate the earlier 2x2 GEMM or
array-add firmware instead, run `build_firmware.cmd benchmark.S` or
`build_firmware.cmd array_add.S`, respectively.

## Build in Gowin EDA

1. Create a Gowin project for `GW1NR-LV9QN88PC6/I5` and set
   `tang_nano_9k_rv32i` as the top module.
2. Add `rv32i_soc.v`, `vendor/picorv32.v`, and `tangnano9k_rv32i.cst`.
3. Run `build_firmware.cmd` after editing `gemm_4x4.S`, and keep the
   generated `firmware.hex` in the project working directory so `$readmemh`
   can find it during synthesis.
4. Synthesize and run Place & Route. Record LUT, register, memory, and timing
   results before programming the board.
5. Program SRAM first. Hold BTN1 during reset, release it, then check for
   `RV32I GEMM 4x4 CYCLES=0x00002E39 SUM=0x00001350` at 115200 baud,
   8-N-1, and verify the LED pattern. The physical result was stable across
   three runs.

No FPGA bitstream is included. The Gowin build and physical UART/LED behavior
must be confirmed with the board and local Gowin installation.

The current benchmark measures a small scalar GEMM on RV32I. It is a
functional baseline, not an RVV or accelerator comparison. The reported
count is the PicoRV32 Zicntr cycle delta; UART time is not included.

## Custom MAC4 experiment

The SoC also includes a memory-mapped four-lane signed INT8 dot-product unit.
It computes `sum(A[i] * B[i])` for four packed byte lanes and returns an
INT32 result. The accelerator benchmark uses it for each element of the same
4x4 GEMM and includes software packing, MMIO writes, completion polling, and
result reads inside `rdcycle`; initialization, checksum, and UART output are
outside the measured interval. This is a custom peripheral, not RVV.

Run the accelerator simulation with:

```powershell
.\run_accel_test.cmd
```

The test verifies signed INT8 lanes, all 16 GEMM outputs, checksum, completion
status, and a cycle count below the scalar baseline. Simulation and three
physical runs reported 3289 cycles (`0x00000CD9`) versus 11833 for the scalar
workload, with checksum `0x00001350` in both cases. At 27 MHz, the MAC4 kernel
takes approximately 121.8 us, a 3.60x cycle improvement. Gowin reports 2
`MULTADDALU18X18` DSPs, 629 registers (10%), 22% Logic, and Fmax 50.913 MHz
with no setup/hold violations under a 50 MHz constraint. See `BITACORA.md` for
the reported LUT/Logic count discrepancy.

`run_accel_test.cmd` rebuilds `firmware.hex` from `gemm_4x4_mac.S`. To program
the accelerator version in Gowin, run `build_firmware.cmd gemm_4x4_mac.S` and
use the generated `firmware.hex` with the same top-level and constraints.
Running `build_firmware.cmd` with no argument regenerates the scalar default.
