#!/usr/bin/env python3
"""Repeticiones de entrenamiento de una CNN bajo precision simulada.

El avance numerico, optimizador, pesos maestros y gradientes se realizan en FP32.
FP16_sim simula redondeo de pesos/activaciones en forward.
INT8_QAT_sim simula cuantizacion simetrica por tensor en forward y usa STE.
Esto NO mide speedup ni equivale a ejecutar entrenamiento nativo FP16/INT8/RVV.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.nn.functional as F

MODES = ("FP32", "FP16_sim", "INT8_QAT_sim")
DEFAULT_SEEDS = (42, 7, 99, 123, 2026)
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "resultados/multisemilla"


def fake_precision(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Simulacion en forward, con gradiente identidad aproximado (STE)."""
    if mode == "FP32":
        return x
    if mode == "FP16_sim":
        rounded = x.detach().to(torch.float16).to(torch.float32)
        return x + (rounded - x).detach()
    if mode == "INT8_QAT_sim":
        # Cuantizacion simetrica dinamica por tensor, no QAT entero nativo.
        scale = (x.detach().abs().max() / 127.0).clamp(min=1e-8)
        rounded = (x.detach() / scale).round().clamp(-127, 127) * scale
        return x + (rounded - x).detach()
    raise ValueError(f"Modo desconocido: {mode}")


class SmallCNN(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(8 * 4 * 4, 32)
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        def q(t: torch.Tensor) -> torch.Tensor:
            return fake_precision(t, self.mode)

        x = q(x)
        x = F.conv2d(x, q(self.conv.weight), q(self.conv.bias), stride=1, padding=1)
        x = q(F.relu(x))
        x = q(F.max_pool2d(x, 2))
        x = x.flatten(1)
        x = F.linear(x, q(self.fc1.weight), q(self.fc1.bias))
        x = q(F.relu(x))
        return F.linear(x, q(self.fc2.weight), q(self.fc2.bias))


def evaluate(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y).item()
        accuracy = (logits.argmax(dim=1) == y).float().mean().item()
    return loss, accuracy


def make_data(split_seed: int):
    dataset = load_digits()
    features = dataset.images.astype(np.float32) / 16.0
    targets = dataset.target.astype(np.int64)
    indices = np.arange(len(targets))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=split_seed, stratify=targets
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.25, random_state=split_seed,
        stratify=targets[train_val_idx]
    )

    def as_tensors(ii):
        return (torch.from_numpy(features[ii, None, :, :].copy()),
                torch.from_numpy(targets[ii].copy()))

    return as_tensors(train_idx), as_tensors(val_idx), as_tensors(test_idx)


def write_csv(path: Path, rows: list[dict], headers: list[str] | None = None):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def mean_std(values) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def main():
    parser = argparse.ArgumentParser(description="CNN: FP32 vs FP16 e INT8 simulados, varias semillas")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("epochs y batch-size deben ser positivos; lr debe ser >0")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Las semillas deben ser diferentes")

    torch.set_num_threads(2)
    (xtr, ytr), (xval, yval), (xte, yte) = make_data(args.split_seed)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Digits 8x8 | train={len(ytr)} val={len(yval)} test={len(yte)}")
    print(f"PyTorch={torch.__version__} | CPU | split_seed={args.split_seed}")
    print(f"Semillas: {args.seeds} | epocas={args.epochs}")
    print("ATENCION: FP16/INT8 simulados en forward; pesos maestros, operaciones y gradientes FP32.")
    print("No interpretar tiempos de CPU como rendimiento de FP16/INT8 o RISC-V.\n")

    curvas, runs = [], []
    for seed in args.seeds:
        for mode in MODES:
            # Equidad: misma inicializacion y orden de lotes entre modos para cada semilla.
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = SmallCNN(mode)
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
            rng = np.random.default_rng(seed)
            primera_epoca_90 = None
            mejor_val_loss = float("inf")
            mejor_val_epoca = None
            last_train_loss = last_val_loss = last_val_acc = float("nan")

            for epoch in range(1, args.epochs + 1):
                model.train()
                indices = rng.permutation(len(ytr))
                total_loss = 0.0
                for start in range(0, len(indices), args.batch_size):
                    batch = indices[start:start + args.batch_size]
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xtr[batch])
                    loss = F.cross_entropy(logits, ytr[batch])
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(batch)
                train_loss = total_loss / len(ytr)
                val_loss, val_acc = evaluate(model, xval, yval)
                curvas.append({
                    "semilla": seed, "modo": mode, "epoca": epoch,
                    "perdida_entrenamiento": round(train_loss, 9),
                    "perdida_validacion": round(val_loss, 9),
                    "exactitud_validacion": round(val_acc, 9)
                })
                if val_acc >= 0.90 and primera_epoca_90 is None:
                    primera_epoca_90 = epoch
                if val_loss < mejor_val_loss:
                    mejor_val_loss, mejor_val_epoca = val_loss, epoch
                last_train_loss, last_val_loss, last_val_acc = train_loss, val_loss, val_acc

            test_loss, test_acc = evaluate(model, xte, yte)
            nparams = sum(p.numel() for p in model.parameters())
            bits = {"FP32": 32, "FP16_sim": 16, "INT8_QAT_sim": 8}[mode]
            row = {
                "semilla": seed, "modo": mode,
                "exactitud_test": round(test_acc, 9),
                "perdida_test": round(test_loss, 9),
                "exactitud_validacion_final": round(last_val_acc, 9),
                "perdida_validacion_final": round(last_val_loss, 9),
                "perdida_entrenamiento_final": round(last_train_loss, 9),
                "primera_epoca_90pct_validacion": primera_epoca_90,
                "mejor_epoca_perdida_validacion": mejor_val_epoca,
                "mejor_perdida_validacion": round(mejor_val_loss, 9),
                "pesos_y_sesgos": nparams,
                "bytes_teoricos_exportacion": nparams * bits // 8,
            }
            runs.append(row)
            print(f"semilla={seed:4} modo={mode:13} "
                  f"acc_test={test_acc*100:6.2f}% acc_val={last_val_acc*100:6.2f}% "
                  f"loss_val={last_val_loss:.4f} epoca90={primera_epoca_90}")

    global_rows = []
    for mode in MODES:
        subset = [r for r in runs if r["modo"] == mode]
        a_mean, a_std = mean_std([r["exactitud_test"] for r in subset])
        vl_mean, vl_std = mean_std([r["perdida_validacion_final"] for r in subset])
        global_rows.append({
            "modo": mode, "repeticiones": len(subset),
            "exactitud_test_media": round(a_mean, 9),
            "exactitud_test_desv_est_muestral": round(a_std, 9),
            "perdida_val_media": round(vl_mean, 9),
            "perdida_val_desv_est_muestral": round(vl_std, 9),
            "bytes_teoricos_exportacion": subset[0]["bytes_teoricos_exportacion"]
        })

    paired = []
    by_key = {(r["semilla"], r["modo"]): r for r in runs}
    for seed in args.seeds:
        baseline = by_key[(seed, "FP32")]
        for mode in MODES[1:]:
            other = by_key[(seed, mode)]
            paired.append({
                "semilla": seed, "modo_comparado": mode,
                "diferencia_exactitud_test_puntos_pct": round(
                    (other["exactitud_test"] - baseline["exactitud_test"]) * 100, 6
                ),
                "diferencia_loss_val_final": round(
                    other["perdida_validacion_final"] - baseline["perdida_validacion_final"], 9
                )
            })

    means_per_epoch = []
    for mode in MODES:
        for epoch in range(1, args.epochs + 1):
            subset = [r for r in curvas if r["modo"] == mode and r["epoca"] == epoch]
            mean_loss, std_loss = mean_std([r["perdida_validacion"] for r in subset])
            mean_acc, std_acc = mean_std([r["exactitud_validacion"] for r in subset])
            means_per_epoch.append({
                "modo": mode, "epoca": epoch,
                "loss_val_media": round(mean_loss, 9),
                "loss_val_desv_est_muestral": round(std_loss, 9),
                "acc_val_media": round(mean_acc, 9),
                "acc_val_desv_est_muestral": round(std_acc, 9),
            })

    write_csv(args.output / "curvas_por_semilla.csv", curvas)
    write_csv(args.output / "resumen_por_semilla.csv", runs)
    write_csv(args.output / "resumen_global.csv", global_rows)
    write_csv(args.output / "diferencias_pareadas.csv", paired)
    write_csv(args.output / "curvas_promedio.csv", means_per_epoch)

    metadata = {
        "dataset": "sklearn load_digits: imagenes 8x8", "arquitectura":
        "Conv2d(1,8,3,padding=1)+ReLU+MaxPool2d(2)+Dense(128,32)+ReLU+Dense(32,10)",
        "semillas": args.seeds, "semilla_particiones_fijas": args.split_seed,
        "epocas": args.epochs, "batch_size": args.batch_size,
        "learning_rate": args.lr, "momentum_sgd": 0.9,
        "muestras": {"train": len(ytr), "val": len(yval), "test": len(yte)},
        "pytorch": str(torch.__version__), "dispositivo": "CPU",
        "nota_precision": ("Todas las operaciones se ejecutan en FP32. "
                           "FP16_sim redondea a FP16 solo en forward; "
                           "INT8_QAT_sim usa cuantizacion simetrica dinamica por tensor "
                           "en forward con STE. Los parametros maestros y gradientes son FP32."),
        "nota_memoria": "Bytes teoricos para exportar parametros, no consumo real del entrenamiento.",
        "nota_comparabilidad": ("Mismas particiones, orden de lotes e inicializacion "
                                "por semilla entre las modalidades. Entre repeticiones "
                                "varian la inicializacion y el orden de lotes, no la particion."),
        "nota_riscv": "No mide speedup de RISC-V ni compara hardware escalar y RVV.",
    }
    (args.output / "metodologia.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\n===== RESUMEN: MEDIA ± DESVIACION ESTANDAR ({len(args.seeds)} semillas) =====")
    for row in global_rows:
        print(f"{row['modo']:13} exactitud_test="
              f"{row['exactitud_test_media']*100:.2f}% ± "
              f"{row['exactitud_test_desv_est_muestral']*100:.2f} pp | "
              f"loss_val={row['perdida_val_media']:.4f} ± "
              f"{row['perdida_val_desv_est_muestral']:.4f}")
    print("\nResultados guardados en:", args.output)
    for name in ("resumen_global.csv", "resumen_por_semilla.csv", "diferencias_pareadas.csv", "curvas_promedio.csv", "curvas_por_semilla.csv", "metodologia.json"):
        print(" -", name)


if __name__ == "__main__":
    main()
