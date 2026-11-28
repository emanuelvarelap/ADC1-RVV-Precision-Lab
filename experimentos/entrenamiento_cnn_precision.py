#!/usr/bin/env python3
"""Experimento de aprendizaje CNN: FP32 y cuantizacion simulada FP16/INT8.

Este script compara calidad de aprendizaje con identica arquitectura, particiones,
semilla e hiperparametros. TODA la aritmetica se ejecuta en FP32; FP16/INT8
simulan la precision de pesos/activaciones durante forward (fake precision),
utilizando parametros maestros y gradientes FP32 con straight-through estimator.
No mide aceleracion de hardware ni implementa entrenamiento INT8 nativo.
"""
from __future__ import annotations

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

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.01
MODES = ("FP32", "FP16_sim", "INT8_QAT_sim")
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "resultados/entrenamiento"


def fake_precision(x: torch.Tensor, mode: str) -> torch.Tensor:
    """FP32 in backward; simulated rounding in forward, using STE."""
    if mode == "FP32":
        return x
    if mode == "FP16_sim":
        rounded = x.detach().to(torch.float16).to(torch.float32)
        return x + (rounded - x).detach()
    if mode == "INT8_QAT_sim":
        # Simulacion sencilla: cuantizacion simetrica, una escala por tensor.
        scale = (x.detach().abs().max() / 127.0).clamp(min=1e-8)
        rounded = (x.detach() / scale).round().clamp(-127, 127) * scale
        return x + (rounded - x).detach()
    raise ValueError(f"Modo desconocido: {mode}")


class SmallCNN(nn.Module):
    """CNN sencilla para imagenes de 8x8: conv -> pool -> dense -> logits."""

    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.conv = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(8 * 4 * 4, 32)
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = lambda t: fake_precision(t, self.mode)
        x = q(x)
        x = F.conv2d(x, q(self.conv.weight), q(self.conv.bias), stride=1, padding=1)
        x = q(F.relu(x))
        x = q(F.max_pool2d(x, 2))
        x = x.flatten(1)
        x = F.linear(x, q(self.fc1.weight), q(self.fc1.bias))
        x = q(F.relu(x))
        return F.linear(x, q(self.fc2.weight), q(self.fc2.bias))


def evaluate(model, x, y):
    model.eval()
    with torch.no_grad():
        logits = model(x)
        loss = F.cross_entropy(logits, y).item()
        correct = (logits.argmax(dim=1) == y).sum().item()
    return loss, correct / len(y)


def make_data():
    digits = load_digits()
    features = digits.images.astype(np.float32) / 16.0
    targets = digits.target.astype(np.int64)
    idx = np.arange(len(targets))
    train_val, test = train_test_split(idx, test_size=0.2, random_state=SEED, stratify=targets)
    train, val = train_test_split(train_val, test_size=0.25, random_state=SEED, stratify=targets[train_val])

    def as_tensors(indices):
        x = torch.from_numpy(features[indices, None, :, :].copy())
        y = torch.from_numpy(targets[indices].copy())
        return x, y
    return as_tensors(train), as_tensors(val), as_tensors(test)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (xtr, ytr), (xval, yval), (xte, yte) = make_data()
    print(f"Digits 8x8 | train={len(ytr)} validacion={len(yval)} test={len(yte)}")
    print(f"PyTorch={torch.__version__} | CPU | seed={SEED}")
    print("FP16_sim e INT8_QAT_sim: redondeo simulado en forward; acumulaciones y gradientes FP32.")
    print("No interpretar los tiempos como speedup de FP16, INT8 ni RISC-V.\n")

    all_rows, summaries = [], []
    for mode in MODES:
        # Inicializacion identica del modelo para todos los modos.
        torch.manual_seed(SEED)
        model = SmallCNN(mode)
        optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9)
        rng = np.random.default_rng(SEED)
        train_rows = []
        for epoch in range(1, EPOCHS + 1):
            model.train()
            order = rng.permutation(len(ytr))
            losses = []
            for start in range(0, len(order), BATCH_SIZE):
                indices = order[start:start + BATCH_SIZE]
                optimizer.zero_grad(set_to_none=True)
                logits = model(xtr[indices])
                loss = F.cross_entropy(logits, ytr[indices])
                loss.backward()
                optimizer.step()
                losses.append((loss.item(), len(indices)))
            train_loss = sum(loss * n for loss, n in losses) / len(ytr)
            val_loss, val_acc = evaluate(model, xval, yval)
            row = dict(modo=mode, epoca=epoch, perdida_entrenamiento=round(train_loss, 8),
                       perdida_validacion=round(val_loss, 8), exactitud_validacion=round(val_acc, 8))
            train_rows.append(row)
            all_rows.append(row)
            if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
                print(f"{mode:13} epoca={epoch:2d} loss_train={train_loss:.4f} "
                      f"loss_val={val_loss:.4f} acc_val={val_acc * 100:.2f}%")

        test_loss, test_acc = evaluate(model, xte, yte)
        weight_count = sum(p.numel() for p in model.parameters())
        storage_bits = {"FP32": 32, "FP16_sim": 16, "INT8_QAT_sim": 8}[mode]
        summaries.append(dict(modo=mode, exactitud_test=round(test_acc, 8),
                              perdida_test=round(test_loss, 8),
                              pesos_y_sesgos=weight_count,
                              bytes_teoricos_exportacion=weight_count * storage_bits // 8,
                              notas="Tamaño nominal teorico; entrenamiento usa parametros FP32"))
        print(f"{mode:13} TEST acc={test_acc * 100:.2f}% loss={test_loss:.4f}\n")

    with (OUTPUT_DIR / "curvas_aprendizaje.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    with (OUTPUT_DIR / "resumen_experimento.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    meta = dict(seed=SEED, epocas=EPOCHS, batch_size=BATCH_SIZE, tasa_aprendizaje=LEARNING_RATE,
                arquitectura="Conv2d(1,8,3,padding=1) + ReLU + MaxPool2d(2) + Dense(128,32) + ReLU + Dense(32,10)",
                dataset="sklearn load_digits 8x8", muestras=dict(entrenamiento=len(ytr),validacion=len(yval),test=len(yte)),
                notas="Simulacion de precision con fake quantization y STE. No compara rendimiento nativo de hardware ni implementa INT8 de entrenamiento nativo.",
                python_torch=str(torch.__version__), resultados=summaries)
    (OUTPUT_DIR / "metodologia.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Archivos creados:")
    for name in ("curvas_aprendizaje.csv", "resumen_experimento.csv", "metodologia.json"):
        print(" -", OUTPUT_DIR / name)


if __name__ == "__main__":
    main()
