
#!/usr/bin/env python3
"""Genera vectores INT8/INT32 para Tang Nano 9K y Nexys 4 DDR."""

import argparse
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "hardware/common/vectores"

DEFAULT_CNN = (
    ROOT.parent
    / "ADC1_RVV_precision_lab"
    / "resultados_backprop/cnn_real_int8"
    / "conv3_grad_pesos_dW_int8.bin"
)


def guardar(nombre, m, k, n, a, b, sa, sb, origen, indices=None):
    assert len(a) == m * k
    assert len(b) == k * n
    assert all(-127 <= v <= 127 for v in (*a, *b))

    c = [
        sum(a[i*k+p] * b[p*n+j] for p in range(k))
        for i in range(m)
        for j in range(n)
    ]

    assert all(-(2**31) <= v < 2**31 for v in c)

    carpeta = DEST / nombre
    carpeta.mkdir(parents=True, exist_ok=True)

    for archivo, datos, bits in (
        ("A.mem", a, 8),
        ("B.mem", b, 8),
        ("C_expected.mem", c, 32),
    ):
        mascara = (1 << bits) - 1

        with (carpeta / archivo).open("w") as f:
            for valor in datos:
                f.write(
                    f"{valor & mascara:0{bits//4}X}\n"
                )

    metadata = {
        "M": m,
        "K": k,
        "N": n,
        "tipo_operandos": "INT8 con signo",
        "tipo_acumulador": "INT32 con signo",
        "orden": "row-major",
        "escala_A": sa,
        "escala_B": sb,
        "origen": origen,
        "indices_seleccionados": indices,
    }

    (carpeta / "metadata.json").write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        f"[OK] {nombre}: "
        f"({m}x{k})@({k}x{n}) "
        f"MAC={m*k*n}"
    )


def cargar_bloque_cnn(ruta):
    datos = ruta.read_bytes()

    formato = "<8sIIIff"
    cabecera = struct.calcsize(formato)

    if len(datos) < cabecera:
        raise ValueError("Cabecera incompleta")

    magic, m, k, n, sa, sb = struct.unpack_from(
        formato, datos
    )

    if magic != b"RVVINT81":
        raise ValueError("Formato INT8 incorrecto")

    if not (
        1 <= m <= 4096
        and 1 <= k <= 4096
        and 1 <= n <= 4096
    ):
        raise ValueError("Dimensiones invalidas")

    na = m * k
    nb = k * n
    nc = m * n

    if len(datos) < cabecera + na + nb + 8*nc:
        raise ValueError("Archivo incompleto")

    a = struct.unpack_from(
        f"<{na}b", datos, cabecera
    )

    b = struct.unpack_from(
        f"<{nb}b", datos, cabecera + na
    )

    return m, k, n, sa, sb, a, b


def preparar_cnn(ruta):
    m0, k0, n0, sa, sb, a0, b0 = cargar_bloque_cnn(
        ruta
    )

    if m0 < 4 or k0 < 16 or n0 < 4:
        raise ValueError("Bloque CNN demasiado pequeno")

    # Elegimos una submatriz con actividad numérica.
    # Es determinista, pero NO un muestreo estadístico.
    puntuaciones = [
        sum(abs(a0[i*k0+p]) for i in range(m0))
        * sum(abs(b0[p*n0+j]) for j in range(n0))
        for p in range(k0)
    ]

    ks = sorted(
        sorted(
            range(k0),
            key=lambda p: (-puntuaciones[p], p)
        )[:16]
    )

    filas = sorted(
        sorted(
            range(m0),
            key=lambda i: (
                -sum(abs(a0[i*k0+p]) for p in ks),
                i
            )
        )[:4]
    )

    columnas = sorted(
        sorted(
            range(n0),
            key=lambda j: (
                -sum(abs(b0[p*n0+j]) for p in ks),
                j
            )
        )[:4]
    )

    a = [
        a0[i*k0+p]
        for i in filas
        for p in ks
    ]

    b = [
        b0[p*n0+j]
        for p in ks
        for j in columnas
    ]

    guardar(
        "cnn_conv3_dW_4x16x4",
        4, 16, 4,
        a, b, sa, sb,
        "Submatriz INT8 de Conv3 dW (Fashion-MNIST)",
        {
            "filas": filas,
            "indices_K": ks,
            "columnas": columnas,
        },
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cnn-bin",
        type=Path,
        default=DEFAULT_CNN,
    )

    args = parser.parse_args()

    # Caso sencillo, determinista y con signos mixtos.
    a = [
        ((i*19+p*11) % 29)-14
        for i in range(4)
        for p in range(8)
    ]

    b = [
        ((p*7+j*13) % 31)-15
        for p in range(8)
        for j in range(4)
    ]

    a[0] = -127
    b[0] = 127

    guardar(
        "sintetico_4x8x4",
        4, 8, 4,
        a, b,
        1/64, 1/128,
        "Datos sinteticos deterministas",
    )

    if args.cnn_bin.is_file():
        preparar_cnn(args.cnn_bin)
    else:
        print(
            "[AVISO] No se encontro el bloque CNN:",
            args.cnn_bin
        )
        print(
            "Se genero el caso sintetico. "
            "Para el caso CNN utiliza --cnn-bin RUTA."
        )


if __name__ == "__main__":
    main()
