#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
CAPA="${1:-conv2}"
VLEN="${2:-256}"
case "$CAPA" in conv2|conv3) ;; *) echo 'Uso: bash probar_bloques_cnn.sh conv2|conv3 [128|256|512]' >&2; exit 2;; esac
case "$VLEN" in 128|256|512) ;; *) echo 'VLEN debe ser 128, 256 o 512' >&2; exit 2;; esac

for cmd in riscv64-linux-gnu-gcc qemu-riscv64; do
  if ! command -v "$cmd" >/dev/null; then echo "Falta la herramienta: $cmd" >&2; exit 2; fi
done

riscv64-linux-gnu-gcc -O2 -fno-tree-vectorize -static -march=rv64gc -mabi=lp64d riscv/kernels/gemm_bloques_cnn.c -o gemm_bloques_scalar -lm
riscv64-linux-gnu-gcc -O2 -fno-tree-vectorize -static -march=rv64gcv -mabi=lp64d -DUSE_RVV riscv/kernels/gemm_bloques_cnn.c -o gemm_bloques_rvv -lm

printf '\n=== Referencia escalar: %s ===\n' "$CAPA"
qemu-riscv64 -cpu rv64 ./gemm_bloques_scalar "$CAPA" scalar
for modo in basic optimized; do
  printf '\n=== RVV %s: %s, VLEN=%s ===\n' "$modo" "$CAPA" "$VLEN"
  qemu-riscv64 -cpu "rv64,v=true,vlen=${VLEN},elen=64,vext_spec=v1.0" ./gemm_bloques_rvv "$CAPA" "$modo"
done
printf '\nPruebas funcionales completadas. Los tiempos de QEMU NO son speedups de hardware real.\n'
