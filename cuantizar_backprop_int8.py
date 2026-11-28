#!/usr/bin/env python3
"""
Experimento de precisión reducida para GEMM de entrenamiento.

Compara:
- FP32: referencia NumPy existente.
- FP16: operandos redondeados a FP16, acumulación FP32.
- INT8: cuantización simétrica, acumulación INT32.

No mide rendimiento de hardware ni entrena la CNN completa.
"""

from pathlib import Path
import csv
import struct
import numpy as np

BASE = Path("resultados_backprop")
SALIDA = BASE / "precision_reducida"
SALIDA.mkdir(parents=True, exist_ok=True)


def cuantizar_int8(tensor):
    tensor = np.asarray(tensor, dtype=np.float32)

    escala = np.float32(
        float(np.max(np.abs(tensor))) / 127.0
    )

    if escala == 0:
        escala = np.float32(1.0)

    q = np.clip(
        np.rint(tensor.astype(np.float64) / float(escala)),
        -127,
        127
    )

    return q.astype(np.int8), escala


def metricas(referencia, calculado):
    r = np.asarray(referencia, dtype=np.float64)
    c = np.asarray(calculado, dtype=np.float64)

    diferencia = c - r

    nr = float(np.linalg.norm(r))
    nc = float(np.linalg.norm(c))

    coseno = (
        float(np.sum(r * c) / (nr * nc))
        if nr > 0 and nc > 0
        else float("nan")
    )

    return (
        float(np.max(np.abs(diferencia))),
        float(np.sqrt(np.mean(diferencia ** 2))),
        float(np.linalg.norm(diferencia) / max(nr, 1e-30)),
        coseno,
    )


registros = []

for capa in ("conv2", "conv3"):

    ruta = BASE / f"{capa}_referencia_fp32.npz"

    with np.load(ruta) as datos:

        x, w, dy = (
            np.asarray(datos[t], dtype=np.float32)
            for t in ("x", "w", "dy")
        )

        y, dw, dx = (
            np.asarray(datos[t], dtype=np.float32)
            for t in ("y", "dw", "dx")
        )

        # Cuantizar cada tensor original una sola vez.
        qx, sx = cuantizar_int8(x)
        qw, sw = cuantizar_int8(w)
        qdy, sdy = cuantizar_int8(dy)

        operaciones = (
            ("forward", x, w, y, qx, qw, sx, sw),

            ("grad_pesos_dW",
             x.T, dy, dw,
             qx.T, qdy, sx, sdy),

            ("grad_activaciones_dX",
             dy, w.T, dx,
             qdy, qw.T, sdy, sw),
        )

        for nombre, a, b, referencia, qa, qb, sa, sb in operaciones:

            m, k = a.shape
            kb, n = b.shape

            assert k == kb
            assert referencia.shape == (m, n)

            # Garantizar acumulación INT32 sin overflow
            # para estas dimensiones y valores INT8.
            assert k * 127 * 127 < 2**31

            # FP16: redondear operandos y acumular en FP32.
            a16 = a.astype(np.float16).astype(np.float32)
            b16 = b.astype(np.float16).astype(np.float32)

            resultado_fp16 = a16 @ b16

            # INT8: operaciones aritméticas enteras reales.
            qa = np.ascontiguousarray(qa, dtype=np.int8)
            qb = np.ascontiguousarray(qb, dtype=np.int8)

            acumulado_int32 = (
                qa.astype(np.int32)
                @ qb.astype(np.int32)
            )

            resultado_int8 = (
                acumulado_int32.astype(np.float32)
                * np.float32(sa * sb)
            )

            for metodo, calculado in (
                ("FP16_entradas_acum_FP32", resultado_fp16),
                ("INT8_entradas_acum_INT32", resultado_int8),
            ):

                error_max, rmse, error_rel, coseno = metricas(
                    referencia,
                    calculado
                )

                registros.append([
                    capa,
                    nombre,
                    metodo,
                    m, k, n,
                    m * k * n,
                    error_max,
                    rmse,
                    error_rel,
                    coseno,
                ])

                print(
                    f"{capa} {nombre:21s} "
                    f"{metodo:24s} "
                    f"error_rel_L2={error_rel:.5%} "
                    f"coseno={coseno:.7f}"
                )

            # Exportación reproducible para RISC-V y FPGA.
            #
            # Formato little-endian:
            # 8 bytes magic RVVINT81
            # 3 uint32: M, K, N
            # 2 float32: escala A, escala B
            # A: M*K valores int8
            # B: K*N valores int8
            # C_int32: M*N valores int32
            # C_FP32: M*N valores float32

            ruta_bin = SALIDA / f"{capa}_{nombre}_int8.bin"

            with ruta_bin.open("wb") as f:

                f.write(struct.pack(
                    "<8sIIIff",
                    b"RVVINT81",
                    m, k, n,
                    float(sa),
                    float(sb)
                ))

                f.write(qa.tobytes(order="C"))
                f.write(qb.tobytes(order="C"))

                f.write(
                    np.asarray(
                        acumulado_int32,
                        dtype="<i4",
                        order="C"
                    ).tobytes(order="C")
                )

                f.write(
                    np.asarray(
                        referencia,
                        dtype="<f4",
                        order="C"
                    ).tobytes(order="C")
                )


ruta_csv = SALIDA / "comparacion_precision.csv"

with ruta_csv.open(
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "capa",
        "operacion",
        "metodo",
        "M", "K", "N",
        "MAC",
        "error_max",
        "RMSE",
        "error_relativo_L2",
        "coseno",
    ])

    writer.writerows(registros)


print()
print("Exportación completa.")
print(f"Resultados: {ruta_csv}")
print("Generados 6 bloques INT8 con referencias INT32 y FP32.")
print("No se han medido ciclos ni velocidad de hardware.")
