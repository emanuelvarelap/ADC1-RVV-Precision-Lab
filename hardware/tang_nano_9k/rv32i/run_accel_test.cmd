@echo off
setlocal
cd /d "%~dp0"

call build_firmware.cmd gemm_4x4_mac.S
if errorlevel 1 exit /b %errorlevel%

where iverilog >nul 2>nul
if errorlevel 1 (
	echo Icarus Verilog is required. Install iverilog and vvp, then run this script again.
	exit /b 1
)
where vvp >nul 2>nul
if errorlevel 1 (
	echo The vvp runtime is required. Install Icarus Verilog and run this script again.
	exit /b 1
)

if not exist build mkdir build
iverilog -g2012 -s tb_rv32i_soc -Ptb_rv32i_soc.ACCELERATOR_TEST=1 -o build\tb_rv32i_accel.vvp vendor\picorv32.v rv32i_soc.v tb_rv32i_soc.v
if errorlevel 1 exit /b %errorlevel%

vvp build\tb_rv32i_accel.vvp
if errorlevel 1 exit /b %errorlevel%
