
#!/usr/bin/env python3
"""
Extrae GEMM de Conv2 y Conv3 a partir de Fashion-MNIST real.

Entrenamiento y autograd: FP32.
Cuantizacion posterior: INT8 simetrica por tensor.
Acumulacion: INT32.

No representa entrenamiento INT8 nativo.
"""

from pathlib import Path
from types import SimpleNamespace
import csv
import struct

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from entrenamiento_cnn_compleja import CNNCompleja, build_data


SEED = 42
BATCH = 2
PASOS = 10

DEST = Path("resultados/backprop/cnn_real_int8")


def forward_con_capturas(model, imagenes):

    x = F.relu(
        F.conv2d(
            imagenes, model.conv1.weight,
            model.conv1.bias, padding=1
        )
    )

    entrada2 = x
    entrada2.retain_grad()

    z2 = F.conv2d(
        entrada2, model.conv2.weight,
        model.conv2.bias, padding=1
    )
    z2.retain_grad()

    x = F.max_pool2d(F.relu(z2), 2)

    entrada3 = x
    entrada3.retain_grad()

    z3 = F.conv2d(
        entrada3, model.conv3.weight,
        model.conv3.bias, padding=1
    )
    z3.retain_grad()

    x = F.max_pool2d(F.relu(z3), 2).flatten(1)

    x = F.relu(
        F.linear(x, model.fc1.weight, model.fc1.bias)
    )

    logits = F.linear(
        x, model.fc2.weight, model.fc2.bias
    )

    capturas = (
        ("conv2", entrada2, z2, model.conv2),
        ("conv3", entrada3, z3, model.conv3),
    )

    return logits, capturas


def cuantizar(x):

    x = np.asarray(x, dtype=np.float32)

    vmax = float(np.max(np.abs(x)))

    escala = np.float32(
        vmax / 127.0 if vmax > 0 else 1.0
    )

    q = np.clip(
        np.rint(x.astype(np.float64) / float(escala)),
        -127, 127
    )

    return np.ascontiguousarray(
        q.astype(np.int8)
    ), escala


def guardar(nombre, a, b, referencia):

    a = np.ascontiguousarray(a, dtype=np.float32)
    b = np.ascontiguousarray(b, dtype=np.float32)

    referencia = np.ascontiguousarray(
        referencia, dtype=np.float32
    )

    m, k = a.shape
    assert b.shape[0] == k

    n = b.shape[1]
    assert referencia.shape == (m, n)

    assert k * 127 * 127 < 2**31

    qa, sa = cuantizar(a)
    qb, sb = cuantizar(b)

    acumulado = (
        qa.astype(np.int32)
        @ qb.astype(np.int32)
    )

    reconstruido = (
        acumulado.astype(np.float32)
        * np.float32(sa * sb)
    )

    diferencia = (
        reconstruido.astype(np.float64)
        - referencia.astype(np.float64)
    )

    error_rel = float(
        np.linalg.norm(diferencia)
        / max(
            np.linalg.norm(
                referencia.astype(np.float64)
            ),
            1e-30
        )
    )

    ruta = DEST / f"{nombre}_int8.bin"

    with ruta.open("wb") as archivo:

        archivo.write(
            struct.pack(
                "<8sIIIff",
                b"RVVINT81",
                m, k, n,
                float(sa), float(sb)
            )
        )

        archivo.write(qa.tobytes())
        archivo.write(qb.tobytes())

        archivo.write(
            np.asarray(
                acumulado, dtype="<i4"
            ).tobytes()
        )

        archivo.write(
            np.asarray(
                referencia, dtype="<f4"
            ).tobytes()
        )

    print(
        f"{nombre:29s} "
        f"({m}x{k})@({k}x{n}) "
        f"MAC={m*k*n:,} "
        f"error_rel_INT8={100*error_rel:.4f}%"
    )

    return [
        nombre, m, k, n,
        m*k*n, error_rel, str(ruta)
    ]


def main():

    torch.set_num_threads(
        min(4, torch.get_num_threads())
    )

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    args = SimpleNamespace(
        train_count=12000,
        val_count=3000,
        test_count=3000
    )

    train, _, _ = build_data(args)

    loader = DataLoader(
        train,
        batch_size=BATCH,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0
    )

    flujo = iter(loader)

    modelo = CNNCompleja("FP32")
    optimizer = torch.optim.Adam(
        modelo.parameters(), lr=0.001
    )

    modelo.train()

    # Actualizaciones reales de entrenamiento.
    for _ in range(PASOS):

        xb, yb = next(flujo)

        optimizer.zero_grad(set_to_none=True)

        perdida = F.cross_entropy(
            modelo(xb), yb
        )

        perdida.backward()
        optimizer.step()

    # Capturar un nuevo lote despues del entrenamiento.
    xb, yb = next(flujo)

    optimizer.zero_grad(set_to_none=True)

    logits, capturas = forward_con_capturas(
        modelo, xb
    )

    perdida = F.cross_entropy(logits, yb)
    perdida.backward()

    if DEST.exists() and list(DEST.glob("*.bin")):
        raise SystemExit(
            f"{DEST} ya contiene binarios. "
            "No se sobrescriben resultados."
        )

    DEST.mkdir(parents=True, exist_ok=True)

    print(
        f"Fashion-MNIST | semilla={SEED} "
        f"batch={BATCH} "
        f"actualizaciones_previas={PASOS} "
        f"loss={perdida.item():.6f}"
    )

    filas = []

    for capa, entrada, salida, conv in capturas:

        bsize, cin, h, w = entrada.shape
        kernel = conv.kernel_size[0]

        # Construir matriz im2col real.
        parches = F.unfold(
            entrada.detach(),
            kernel_size=kernel,
            padding=1
        )

        L = parches.shape[-1]

        X = (
            parches.transpose(1, 2)
            .reshape(bsize * L, -1)
            .contiguous()
        )

        # Gradiente real que llega a la convolucion.
        dY = (
            salida.grad.detach()
            .permute(0, 2, 3, 1)
            .reshape(bsize * L, -1)
            .contiguous()
        )

        W = (
            conv.weight.detach()
            .reshape(conv.out_channels, -1)
            .T.contiguous()
        )

        # Forward sin el termino de bias.
        Y = (
            (
                salida.detach()
                - conv.bias.detach().view(1, -1, 1, 1)
            )
            .permute(0, 2, 3, 1)
            .reshape(bsize * L, -1)
            .contiguous()
        )

        # Gradiente de pesos calculado por autograd.
        dW_torch = (
            conv.weight.grad.detach()
            .reshape(conv.out_channels, -1)
            .T.contiguous()
        )

        # Verificacion independiente con GEMM.
        dW_gemm = X.T @ dY

        # Gradiente de los parches im2col.
        dX = dY @ W.T

        # Reconstruir gradientes de pixeles.
        dX_fold = F.fold(
            dX.reshape(bsize, L, -1).transpose(1, 2),
            output_size=(h, w),
            kernel_size=kernel,
            padding=1
        )

        error_dw = (
            dW_torch - dW_gemm
        ).abs().max().item()

        error_dx = (
            entrada.grad - dX_fold
        ).abs().max().item()

        print(
            f"{capa} verificacion autograd: "
            f"error_max_dW={error_dw:.3e} "
            f"error_max_dX={error_dx:.3e}"
        )

        filas.extend([
            guardar(
                f"{capa}_forward",
                X.numpy(),
                W.numpy(),
                Y.numpy()
            ),
            guardar(
                f"{capa}_grad_pesos_dW",
                X.T.numpy(),
                dY.numpy(),
                dW_torch.numpy()
            ),
            guardar(
                f"{capa}_grad_activaciones_dX",
                dY.numpy(),
                W.T.numpy(),
                dX.numpy()
            )
        ])

    with (DEST / "indice.csv").open(
        "w", newline="", encoding="utf-8"
    ) as archivo:

        writer = csv.writer(archivo)

        writer.writerow([
            "operacion", "M", "K", "N",
            "MAC", "error_rel_L2", "archivo"
        ])

        writer.writerows(filas)

    print()
    print(f"Exportadas {len(filas)} operaciones GEMM.")
    print("Datos: imagenes y gradientes reales Fashion-MNIST.")
    print("Entrenamiento FP32; cuantizacion INT8 posterior.")


if __name__ == "__main__":
    main()
