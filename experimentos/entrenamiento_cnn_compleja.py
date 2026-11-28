#!/usr/bin/env python3
"""CNN Fashion-MNIST: FP32 frente a FP16/INT8 simulados en forward.

Objetivo: estudiar el efecto de redondear pesos y activaciones sobre la
convergencia del aprendizaje con parametros maestros y gradientes FP32.
NO evalua velocidad nativa FP16/INT8, entrenamiento INT8 real, ni RVV.
El dataset se descarga una sola vez por torchvision.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

MODES = ("FP32", "FP16_sim", "INT8_QAT_sim")
ROOT = Path(__file__).resolve().parents[1]


def fake_precision(x: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "FP32":
        return x
    if mode == "FP16_sim":
        # Redondeo FP16; operacion posterior y gradientes permanecen FP32.
        x_rounded = x.detach().to(torch.float16).to(torch.float32)
        return x + (x_rounded - x).detach()
    if mode == "INT8_QAT_sim":
        # Cuantizacion simetrica simple por tensor, sin exportacion INT8 real.
        scale = (x.detach().abs().max() / 127.0).clamp(min=1e-8)
        x_rounded = (x.detach() / scale).round().clamp(-127, 127) * scale
        return x + (x_rounded - x).detach()
    raise ValueError(mode)


class CNNCompleja(nn.Module):
    """Entrada 1x28x28 -> 32 -> 64 -> pool -> 64 -> pool -> FC 128 -> 10."""

    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        q = lambda z: fake_precision(z, self.mode)
        x = q(x)
        x = q(F.relu(F.conv2d(x, q(self.conv1.weight), q(self.conv1.bias), padding=1)))
        x = q(F.max_pool2d(F.relu(F.conv2d(x, q(self.conv2.weight), q(self.conv2.bias), padding=1)), 2))
        x = q(F.max_pool2d(F.relu(F.conv2d(x, q(self.conv3.weight), q(self.conv3.bias), padding=1)), 2))
        x = x.flatten(1)
        x = q(F.relu(F.linear(x, q(self.fc1.weight), q(self.fc1.bias))))
        return F.linear(x, q(self.fc2.weight), q(self.fc2.bias))


def build_data(args):
    # Importar aqui permite ejecutar --smoke-test sin torchvision ni descarga.
    try:
        from torchvision.datasets import FashionMNIST
    except ImportError as exc:
        raise SystemExit("Falta torchvision. Instala la version compatible con tu torch en .venv.") from exc
    data_dir = ROOT / "datos_fashion_mnist"
    training = FashionMNIST(root=data_dir, train=True, download=True)
    testing = FashionMNIST(root=data_dir, train=False, download=True)
    y_all = np.asarray(training.targets, dtype=np.int64)
    y_test = np.asarray(testing.targets, dtype=np.int64)
    if args.train_count + args.val_count > len(y_all):
        raise ValueError("train-count + val-count supera el conjunto de entrenamiento")
    if args.test_count > len(y_test):
        raise ValueError("test-count supera el conjunto de prueba")
    idx_all = np.arange(len(y_all))
    tr_idx, rest_idx = train_test_split(idx_all, train_size=args.train_count,
                                         random_state=42, stratify=y_all)
    if args.val_count == len(rest_idx):
        val_idx = rest_idx
    else:
        val_idx, _ = train_test_split(rest_idx, train_size=args.val_count,
                                      random_state=42, stratify=y_all[rest_idx])
    if args.test_count == len(y_test):
        te_idx = np.arange(len(y_test))
    else:
        te_idx, _ = train_test_split(np.arange(len(y_test)), train_size=args.test_count,
                                     random_state=42, stratify=y_test)

    def subset(ds, idx):
        arr = ds.data[idx].numpy().copy()
        images = torch.from_numpy(arr).unsqueeze(1).float().div_(255.0)
        labels = torch.as_tensor(np.asarray(ds.targets)[idx].copy(), dtype=torch.long)
        return TensorDataset(images, labels)

    return subset(training, tr_idx), subset(training, val_idx), subset(testing, te_idx)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        out = model(xb)
        loss_sum += F.cross_entropy(out, yb, reduction="sum").item()
        correct += int((out.argmax(dim=1) == yb).sum().item())
        n += yb.numel()
    return loss_sum / n, correct / n


def train_once(mode, seed, args, datasets):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = CNNCompleja(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(seed)
    tr, val, te = datasets
    tr_loader = DataLoader(tr, batch_size=args.batch, shuffle=True,
                           generator=generator, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch, num_workers=0)
    te_loader = DataLoader(te, batch_size=args.batch, num_workers=0)
    rows = []
    first_80 = None
    for ep in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        for xb, yb in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(yb)
        val_loss, val_acc = evaluate(model, val_loader)
        train_loss = loss_total / len(tr)
        if first_80 is None and val_acc >= 0.80:
            first_80 = ep
        rows.append(dict(semilla=seed, modo=mode, epoca=ep,
                         loss_train=round(train_loss, 8), loss_val=round(val_loss, 8),
                         acc_val=round(val_acc, 8)))
        if ep == 1 or ep % 2 == 0 or ep == args.epochs:
            print(f"semilla={seed:5} {mode:12} epoca={ep:2} "
                  f"loss_train={train_loss:.4f} loss_val={val_loss:.4f} "
                  f"acc_val={100*val_acc:.2f}%", flush=True)
    test_loss, test_acc = evaluate(model, te_loader)
    count = sum(p.numel() for p in model.parameters())
    bits = {"FP32": 32, "FP16_sim": 16, "INT8_QAT_sim": 8}[mode]
    result = dict(semilla=seed, modo=mode, acc_test=round(test_acc, 8),
                  loss_test=round(test_loss, 8), acc_val_final=rows[-1]["acc_val"],
                  loss_val_final=rows[-1]["loss_val"], epoca80=first_80,
                  parametros=count, bytes_pesos_nominales=count * bits // 8)
    print(f"TEST semilla={seed:5} {mode:12} acc={100*test_acc:.2f}% "
          f"loss={test_loss:.4f} epoca80={first_80}", flush=True)
    return rows, result


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def smoke_test():
    torch.manual_seed(123)
    for mode in MODES:
        m = CNNCompleja(mode)
        x = torch.rand(4, 1, 28, 28)
        y = torch.tensor([0, 1, 2, 3])
        out = m(x)
        assert tuple(out.shape) == (4, 10)
        loss = F.cross_entropy(out, y)
        loss.backward()
        assert all(p.grad is not None for p in m.parameters())
        print(f"SMOKE {mode}: forward/backward OK, parametros={sum(p.numel() for p in m.parameters())}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42],
                        help="Semillas independientes; p.ej. --seeds 42 7 99 123 2026")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--train-count", type=int, default=12000)
    parser.add_argument("--val-count", type=int, default=3000)
    parser.add_argument("--test-count", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=ROOT / "resultados/cnn_compleja")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 2))
    if args.smoke_test:
        smoke_test()
        return
    if args.epochs <= 0 or min(args.train_count, args.val_count, args.test_count, args.batch) <= 0:
        parser.error("Epocas, batch y cantidades de muestras deben ser positivos")
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("No repitas semillas")
    out = args.output.resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"La carpeta {out} ya tiene archivos: elige otra con --output para no sobrescribir evidencia")
    datasets = build_data(args)
    out.mkdir(parents=True, exist_ok=True)
    count = sum(p.numel() for p in CNNCompleja("FP32").parameters())
    print(f"Fashion-MNIST 28x28 | train={len(datasets[0])} val={len(datasets[1])} "
          f"test={len(datasets[2])} | parametros={count}")
    print(f"torch={torch.__version__} | CPU | semillas={args.seeds} | epocas={args.epochs}")
    print("FP16/INT8: cuantizacion SIMULADA en forward; operaciones y gradientes FP32. Sin medicion RVV.\n")
    all_curves, all_summary = [], []
    for seed in args.seeds:
        for mode in MODES:
            curves, summary = train_once(mode, seed, args, datasets)
            all_curves.extend(curves)
            all_summary.append(summary)
    save_csv(out / "curvas_por_semilla.csv", all_curves)
    save_csv(out / "resumen_por_semilla.csv", all_summary)
    global_rows = []
    for mode in MODES:
        vals = np.array([r["acc_test"] for r in all_summary if r["modo"] == mode])
        global_rows.append(dict(modo=mode, repeticiones=len(vals),
                                exactitud_media=round(float(vals.mean()), 8),
                                desviacion_estandar=round(float(vals.std(ddof=1)), 8) if len(vals)>1 else "",
                                bytes_pesos_nominales=next(r["bytes_pesos_nominales"]
                                    for r in all_summary if r["modo"] == mode)))
    save_csv(out / "resumen_global.csv", global_rows)
    meta = dict(dataset="Fashion-MNIST 28x28 (descarga de torchvision)",
                arquitectura="Conv(1,32,3) -> Conv(32,64,3) -> MaxPool -> Conv(64,64,3) -> MaxPool -> Dense(3136,128) -> Dense(128,10)",
                parametros=count, semillas=args.seeds, seed_particiones=42,
                epocas=args.epochs, batch=args.batch, lr=args.lr,
                muestras=dict(train=len(datasets[0]), val=len(datasets[1]), test=len(datasets[2])),
                torch=str(torch.__version__),
                aviso="FP16 e INT8 son precisiones simuladas solo en forward por STE; pesos maestros y gradientes FP32. No mide velocidad RISC-V ni consumo de memoria real durante entrenamiento.")
    (out / "metodologia.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nResultados:", out)
    for row in global_rows:
        dev = row["desviacion_estandar"]
        suffix = f" ± {100*dev:.2f} pp" if dev != "" else ""
        print(f"{row['modo']:12} accuracy={100*row['exactitud_media']:.2f}%{suffix}")


if __name__ == "__main__":
    main()
