#!/usr/bin/env python3
"""Estudio reproducible de precisión/almacenamiento sobre clasificación real.

No evalúa tiempo de ejecución ni simula RISC-V: mide exactitud, concordancia
con la referencia FP32, y tamaño de pesos/activaciones de una MLP sobre Digits.
Se usa una MLP pequeña como primer escalón experimental; la CNN viene después.
"""
import csv
from pathlib import Path
import platform
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[1]
DATA = load_digits()
X = (DATA.data / 16.0).astype(np.float32)  # imágenes 8x8 en [0,1]
y = DATA.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

# Una capa oculta con ReLU: para empezar con un workload controlado.
model = MLPClassifier(
    hidden_layer_sizes=(64,), activation="relu", solver="lbfgs",
    max_iter=250, random_state=42
)
model.fit(X_train, y_train)
weights = [w.astype(np.float32) for w in model.coefs_]
biases = [b.astype(np.float32) for b in model.intercepts_]


def infer_float(x, dtype):
    a = x.astype(dtype)
    for layer, (w, b) in enumerate(zip(weights, biases)):
        a = (a @ w.astype(dtype) + b.astype(dtype)).astype(dtype)
        if layer < len(weights) - 1:
            a = np.maximum(a, dtype(0))
    return a.astype(np.float32)


def symmetric_int8(a):
    # Esquema de cuantización simétrica por tensor, sin offset.
    max_abs = max(float(np.max(np.abs(a))), 1e-8)
    scale = max_abs / 127.0
    q = np.clip(np.rint(a / scale), -127, 127).astype(np.int8)
    return q, scale


def infer_int8(x):
    # Cuantiza pesos y activaciones, acumula productos como INT32.
    # La ejecución usa NumPy en CPU anfitriona; NO es un kernel RVV
    # ni una implementación INT8 optimizada de hardware.
    a = x.astype(np.float32)
    for layer, (w, b) in enumerate(zip(weights, biases)):
        qa, sa = symmetric_int8(a)
        qw, sw = symmetric_int8(w)
        accumulator = qa.astype(np.int32) @ qw.astype(np.int32)
        a = accumulator.astype(np.float32) * (sa * sw) + b
        if layer < len(weights) - 1:
            a = np.maximum(a, 0)
    return a


logits32 = infer_float(X_test, np.float32)
preds32 = logits32.argmax(axis=1)
weight_count = sum(w.size for w in weights)
results = []
for name, func, bytes_per_weight in [
    ("FP32", lambda: logits32, 4),
    ("FP16", lambda: infer_float(X_test, np.float16), 2),
    ("INT8", lambda: infer_int8(X_test), 1),
]:
    logits = func()
    pred = logits.argmax(axis=1)
    results.append({
        "precision": name,
        "test_samples": len(y_test),
        "accuracy": round(float(accuracy_score(y_test, pred)), 6),
        "agreement_vs_FP32": round(float(np.mean(pred == preds32)), 6),
        "weight_count": weight_count,
        "weight_bytes_nominal": weight_count * bytes_per_weight,
        "weight_kib_nominal": round(weight_count * bytes_per_weight / 1024, 3),
        "max_abs_logit_error_vs_FP32": round(float(np.max(np.abs(logits - logits32))), 6),
    })

out = ROOT / "resultados/precision/digits.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)

print("Experimento: Digits 8x8, red 64-64-10, entrenamiento FP32, semilla 42")
print(f"Python {platform.python_version()} / NumPy {np.__version__}")
for r in results:
    print(f"{r['precision']:4s} | exactitud={r['accuracy']*100:6.2f}% | "
          f"acuerdo FP32={r['agreement_vs_FP32']*100:6.2f}% | "
          f"pesos={r['weight_kib_nominal']:7.3f} KiB | "
          f"error máx. logits={r['max_abs_logit_error_vs_FP32']:.4f}")
print(f"CSV creado: {out}")
print("NOTA: tamaño nominal solo de pesos. INT8 emplea escalas y acumuladores INT32.")
print("NOTA: no medir speedup RISC-V usando estos tiempos de CPU x86/AMD64.")
