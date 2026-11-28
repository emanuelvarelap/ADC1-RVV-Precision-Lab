#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
echo 'Compilando dos versiones RISC-V...'
riscv64-linux-gnu-gcc -O2 -static -march=rv64gc -mabi=lp64d -fno-tree-vectorize riscv/kernels/matmul_riscv.c -o matmul_scalar -lm
riscv64-linux-gnu-gcc -O2 -static -march=rv64gcv -mabi=lp64d -DUSE_RVV riscv/kernels/matmul_riscv.c -o matmul_rvv -lm
echo 'Control escalar:'
qemu-riscv64 -cpu rv64 ./matmul_scalar
echo 'Control RVV con diferentes longitudes de registro:'
for bits in 128 256 512; do
    echo "VLEN=${bits}"
    qemu-riscv64 -cpu "rv64,v=true,vlen=${bits},elen=64,vext_spec=v1.0" ./matmul_rvv
done
echo 'Instrucciones vectoriales reales en el ejecutable:'
riscv64-linux-gnu-objdump -d matmul_rvv | grep -E -m 8 'vsetvli|vle32|vse32|vfmacc' || true
