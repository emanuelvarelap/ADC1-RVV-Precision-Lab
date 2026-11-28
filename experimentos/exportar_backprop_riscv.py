#!/usr/bin/env python3
"""Convierte las referencias de backprop_gemm_cnn.py a GEMM FP32 binarios para RISC-V.

Formato: 8 bytes 'RVVGEMM1' + uint32 M,K,N (little endian) + A,B,C en
float32 little endian, orden C. Los transpuestos se materializan contiguos.
"""
from pathlib import Path
import csv
import struct
import numpy as np

BASE = Path('resultados/backprop')
DEST = BASE / 'archivos_riscv'
DEST.mkdir(parents=True, exist_ok=True)
registros = []

for capa in ('conv2', 'conv3'):
    ruta = BASE / f'{capa}_referencia_fp32.npz'
    if not ruta.exists():
        raise SystemExit(f'Falta {ruta}. Primero ejecuta: python experimentos/backprop_gemm_cnn.py')
    with np.load(ruta) as datos:
        x, w, dy = (datos[t] for t in ('x', 'w', 'dy'))
        y, dw, dx = (datos[t] for t in ('y', 'dw', 'dx'))
        operaciones = (
            ('forward', x, w, y),
            ('grad_pesos_dW', x.T, dy, dw),
            ('grad_activaciones_dX', dy, w.T, dx),
        )
        for nombre, A, B, C in operaciones:
            A = np.asarray(A, dtype='<f4', order='C')
            B = np.asarray(B, dtype='<f4', order='C')
            C = np.asarray(C, dtype='<f4', order='C')
            m, k = A.shape
            kb, n = B.shape
            assert k == kb and C.shape == (m, n)
            ruta_bin = DEST / f'{capa}_{nombre}.bin'
            with ruta_bin.open('wb') as f:
                f.write(struct.pack('<8sIII', b'RVVGEMM1', m, k, n))
                f.write(A.tobytes(order='C'))
                f.write(B.tobytes(order='C'))
                f.write(C.tobytes(order='C'))
            registros.append((capa, nombre, m, k, n, m*k*n, str(ruta_bin)))
            print(f'{capa:5s} {nombre:21s} GEMM=({m}x{k})@({k}x{n}) '
                  f'MAC={m*k*n:,} -> {ruta_bin}')

with (DEST / 'indice.csv').open('w', encoding='utf-8', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['capa','operacion','M','K','N','MAC','archivo'])
    writer.writerows(registros)
print('\nExportación correcta: 6 operaciones con matrices A, B y referencia NumPy FP32.')
