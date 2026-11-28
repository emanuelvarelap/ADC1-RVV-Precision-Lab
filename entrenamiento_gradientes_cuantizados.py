
#!/usr/bin/env python3
"""
Convergencia de CNN con cuantizacion de gradientes dW.

Compara:
- FP32
- INT8_dW_sim
- INT8_QAT_sim
- INT8_QAT_dW_sim

Cuantiza los gradientes de pesos Conv2/Conv3 despues
de autograd y antes de Adam.

Mantiene pesos maestros y optimizador en FP32.
NO ejecuta GEMM INT8 nativa ni operaciones RVV.
"""

import argparse
import csv
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from entrenamiento_cnn_compleja import (
    CNNCompleja,
    build_data,
    evaluate,
)


MODOS = (
    "FP32",
    "INT8_dW_sim",
    "INT8_QAT_sim",
    "INT8_QAT_dW_sim",
)


def cuantizar_dw_(grad):
    """Cuantizacion simetrica INT8 por tensor."""

    original = grad.detach()

    escala = (
        original.abs().max() / 127.0
    ).clamp(min=1e-8)

    aproximado = (
        (original / escala)
        .round()
        .clamp(-127, 127)
        * escala
    )

    diferencia = aproximado - original

    norma = torch.linalg.vector_norm(original).item()

    error_relativo = (
        torch.linalg.vector_norm(diferencia).item()
        / max(norma, 1e-30)
    )

    if norma > 0:
        coseno = F.cosine_similarity(
            original.reshape(1, -1),
            aproximado.reshape(1, -1),
        ).item()
    else:
        coseno = 1.0

    # Se modifica el gradiente antes de optimizer.step().
    grad.copy_(aproximado)

    return error_relativo, coseno


def guardar_csv(ruta, filas):

    if not filas:
        return

    with ruta.open(
        "w", newline="", encoding="utf-8"
    ) as archivo:

        writer = csv.DictWriter(
            archivo,
            fieldnames=list(filas[0]),
        )

        writer.writeheader()
        writer.writerows(filas)


def ejecutar(modo, semilla, args, datasets):

    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)

    modo_forward = (
        "INT8_QAT_sim"
        if "QAT" in modo
        else "FP32"
    )

    modelo = CNNCompleja(modo_forward)

    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=args.lr,
    )

    train, val, test = datasets

    train_loader = DataLoader(
        train,
        batch_size=args.batch,
        shuffle=True,
        generator=torch.Generator().manual_seed(
            semilla
        ),
        num_workers=0,
    )

    val_loader = DataLoader(
        val,
        batch_size=args.batch,
        num_workers=0,
    )

    test_loader = DataLoader(
        test,
        batch_size=args.batch,
        num_workers=0,
    )

    curvas = []

    for epoca in range(1, args.epochs + 1):

        modelo.train()

        perdida_total = 0.0

        medidas = {
            "conv2": [],
            "conv3": [],
        }

        for xb, yb in train_loader:

            optimizador.zero_grad(
                set_to_none=True
            )

            logits = modelo(xb)

            perdida = F.cross_entropy(
                logits, yb
            )

            perdida.backward()

            if "dW" in modo:

                for capa in ("conv2", "conv3"):

                    gradiente = getattr(
                        modelo, capa
                    ).weight.grad

                    resultado = cuantizar_dw_(
                        gradiente
                    )

                    medidas[capa].append(
                        resultado
                    )

            optimizador.step()

            perdida_total += (
                perdida.item() * len(yb)
            )

        loss_val, acc_val = evaluate(
            modelo, val_loader
        )

        registro = {
            "semilla": semilla,
            "modo": modo,
            "epoca": epoca,
            "loss_train": (
                perdida_total / len(train)
            ),
            "loss_val": loss_val,
            "acc_val": acc_val,
        }

        for capa in ("conv2", "conv3"):

            valores = medidas[capa]

            registro[
                f"error_rel_dW_{capa}"
            ] = (
                np.mean([v[0] for v in valores])
                if valores else None
            )

            registro[
                f"coseno_dW_{capa}"
            ] = (
                np.mean([v[1] for v in valores])
                if valores else None
            )

        curvas.append(registro)

        print(
            f"semilla={semilla} "
            f"modo={modo:17s} "
            f"epoca={epoca:2d} "
            f"loss_train={registro['loss_train']:.4f} "
            f"val_acc={100 * acc_val:.2f}%",
            flush=True,
        )

    loss_test, acc_test = evaluate(
        modelo, test_loader
    )

    resumen = {
        "semilla": semilla,
        "modo": modo,
        "acc_test": acc_test,
        "loss_test": loss_test,
        "acc_val_final": curvas[-1]["acc_val"],
        "error_rel_dW_conv2_ep_final":
            curvas[-1]["error_rel_dW_conv2"],
        "error_rel_dW_conv3_ep_final":
            curvas[-1]["error_rel_dW_conv3"],
    }

    print(
        f"TEST semilla={semilla} "
        f"modo={modo:17s} "
        f"acc={100 * acc_test:.2f}%",
        flush=True,
    )

    return curvas, resumen


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
    )

    parser.add_argument(
        "--epochs", type=int, default=3
    )

    parser.add_argument(
        "--batch", type=int, default=128
    )

    parser.add_argument(
        "--lr", type=float, default=0.001
    )

    parser.add_argument(
        "--train-count",
        type=int,
        default=12000,
    )

    parser.add_argument(
        "--val-count",
        type=int,
        default=3000,
    )

    parser.add_argument(
        "--test-count",
        type=int,
        default=3000,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "resultados_gradientes_cuantizados"
        ),
    )

    args = parser.parse_args()

    if (
        len(args.seeds) != len(set(args.seeds))
        or args.epochs < 1
        or args.batch < 1
    ):
        parser.error(
            "Semillas sin repetir y epocas/batch positivos"
        )

    destino = args.output.resolve()

    if destino.exists() and any(destino.iterdir()):
        raise SystemExit(
            f"No se sobrescriben archivos: {destino}"
        )

    torch.set_num_threads(
        min(4, os.cpu_count() or 2)
    )

    datasets = build_data(args)

    destino.mkdir(
        parents=True,
        exist_ok=True,
    )

    curvas = []
    resumenes = []

    print(
        "Cuantizacion de dW despues de autograd."
    )
    print(
        "Pesos maestros y Adam permanecen FP32.\n"
    )

    for semilla in args.seeds:

        for modo in MODOS:

            registros, resumen = ejecutar(
                modo,
                semilla,
                args,
                datasets,
            )

            curvas.extend(registros)
            resumenes.append(resumen)

    guardar_csv(
        destino / "curvas.csv",
        curvas,
    )

    guardar_csv(
        destino / "resumen.csv",
        resumenes,
    )

    print("\nResumen de exactitud en test:")

    for modo in MODOS:

        valores = np.array([
            r["acc_test"]
            for r in resumenes
            if r["modo"] == modo
        ])

        if len(valores) > 1:

            print(
                f"{modo:17s} "
                f"media={100*valores.mean():.3f}% "
                f"desv={100*valores.std(ddof=1):.3f} pp"
            )

        else:

            print(
                f"{modo:17s} "
                f"test={100*valores.mean():.3f}% "
                "(una semilla)"
            )

    print(
        f"\nResultados guardados en: {destino}"
    )


if __name__ == "__main__":
    main()
