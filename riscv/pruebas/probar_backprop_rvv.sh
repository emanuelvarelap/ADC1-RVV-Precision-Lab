#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
CAPA="${1:-conv2}"
OPERACION="${2:-grad_pesos_dW}"
VLEN="${3:-256}"
case "$CAPA" in conv2|conv3) ;; *) echo 'CAPA debe ser conv2 o conv3' >&2; exit 2;; esac
case "$OPERACION" in forward|grad_pesos_dW|grad_activaciones_dX) ;; *) echo 'OPERACION invalida' >&2; exit 2;; esac
case "$VLEN" in 128|256|512) ;; *) echo 'VLEN debe ser 128, 256 o 512' >&2; exit 2;; esac
for cmd in riscv64-linux-gnu-gcc qemu-riscv64; do
    command -v "$cmd" >/dev/null || { echo "Falta herramienta: $cmd" >&2; exit 2; }
done
DATOS="resultados/backprop/archivos_riscv/${CAPA}_${OPERACION}.bin"
if [[ ! -f "$DATOS" ]]; then
    echo "Falta $DATOS. Ejecuta: python exportar_backprop_riscv.py" >&2
    exit 2
fi
riscv64-linux-gnu-gcc -O2 -fno-tree-vectorize -static -march=rv64gc -mabi=lp64d \
    riscv/kernels/gemm_backprop_riscv.c -o gemm_backprop_scalar -lm
riscv64-linux-gnu-gcc -O2 -fno-tree-vectorize -static -march=rv64gcv -mabi=lp64d -DUSE_RVV \
    riscv/kernels/gemm_backprop_riscv.c -o gemm_backprop_rvv -lm
printf '\n=== Referencia escalar: %s / %s ===\n' "$CAPA" "$OPERACION"
qemu-riscv64 -cpu rv64 ./gemm_backprop_scalar "$DATOS" scalar
for modo in basic optimized; do
    printf '\n=== RVV %s: %s / %s, VLEN=%s ===\n' "$modo" "$CAPA" "$OPERACION" "$VLEN"
    qemu-riscv64 -cpu "rv64,v=true,vlen=${VLEN},elen=64,vext_spec=v1.0" \
        ./gemm_backprop_rvv "$DATOS" "$modo"
done
printf '\nNOTA: diferencias exactas frente a NumPy pueden no ser cero por el orden FP32.\n'
printf 'Estos son tests funcionales; NO son mediciones de ciclos ni speedup real.\n'
