#!/usr/bin/env python3
"""Extrae cargas MAC y formas GEMM de la CNN Fashion-MNIST SIN entrenarla.

Usa la arquitectura real declarada en entrenamiento_cnn_compleja.py.
No mide tiempo, ciclos, ancho de banda ni rendimiento RVV. El mapeo GEMM
para convoluciones corresponde a una representacion conceptual tipo im2col.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.fx import symbolic_trace
from torch.fx.passes.shape_prop import ShapeProp

from entrenamiento_cnn_compleja import CNNCompleja


ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = ROOT / "entrenamiento_cnn_compleja.py"


def fmt(shape):
    return "x".join(map(str, shape))


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=128,
                        help="Tamaño de lote para representar operaciones GEMM (default 128)")
    parser.add_argument("--output", type=Path, default=ROOT / "resultados/analisis/cnn_riscv")
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch debe ser positivo")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error(f"La carpeta {output} ya tiene contenido; usa otra ruta --output")
    if not MODEL_SOURCE.exists():
        parser.error(f"No encuentro {MODEL_SOURCE}")

    torch.manual_seed(42)
    model = CNNCompleja("FP32").eval()
    # El modelo usa F.conv2d y F.linear (no los metodos forward de sus
    # modulos nn.Conv2d/nn.Linear). Por eso se inspecciona el grafo FX.
    graph = symbolic_trace(model)
    ShapeProp(graph).propagate(torch.zeros(1, 1, 28, 28))
    observed = []
    for node in graph.graph.nodes:
        if node.op != "call_function" or node.target not in (torch.conv2d, F.linear):
            continue
        weight_node = node.args[1]
        if weight_node.op != "get_attr" or not str(weight_node.target).endswith(".weight"):
            raise RuntimeError(f"No se pudo identificar la capa del nodo {node.name}")
        name = str(weight_node.target).rsplit(".", 1)[0]
        layer = model.get_submodule(name)
        input_shape = tuple(node.args[0].meta["tensor_meta"].shape)
        output_shape = tuple(node.meta["tensor_meta"].shape)
        observed.append((name, layer, input_shape, output_shape))
    if len(observed) != 5:
        raise RuntimeError(f"Se esperaban 5 capas Conv/Linear; se encontraron {len(observed)}")

    layers = []
    gemms = []
    total_mac = 0
    for name, layer, input_shape, output_shape in observed:
        if isinstance(layer, nn.Conv2d):
            if layer.groups != 1:
                raise RuntimeError("El mapeo GEMM de este ejemplo supone groups=1")
            h, w = output_shape[-2:]
            kernel_h, kernel_w = layer.kernel_size
            k = layer.in_channels * kernel_h * kernel_w
            n = layer.out_channels
            spatial_positions = h * w
            m = args.batch * spatial_positions
            mac = spatial_positions * k * n
            typ = "convolucion"
            kernel = f"{kernel_h}x{kernel_w}"
            detail = "im2col conceptual; las transformaciones y col2im no estan incluidas"
        else:
            k, n = layer.in_features, layer.out_features
            m = args.batch
            mac = k * n
            typ = "densa"
            kernel = "-"
            detail = "GEMM directo"
        total_mac += mac
        layers.append({"capa": name, "tipo": typ, "entrada_batch1": fmt(input_shape),
                       "salida_batch1": fmt(output_shape), "kernel": kernel,
                       "mac_por_imagen_forward": mac, "mac_lote_forward": mac * args.batch,
                       "parametros": sum(p.numel() for p in layer.parameters())})
        gemms.append({"capa": name, "fase": "forward", "M": m, "K": k, "N": n,
                      "MAC_GEMM": m*k*n, "interpretacion": detail})
        gemms.append({"capa": name, "fase": "gradiente_pesos_dW", "M": k, "K": m, "N": n,
                      "MAC_GEMM": m*k*n,
                      "interpretacion": "Formulacion conceptual dW=X^T*dY; excluye otras operaciones"})
        gemms.append({"capa": name, "fase": "gradiente_entradas_dX", "M": m, "K": n, "N": k,
                      "MAC_GEMM": m*k*n,
                      "interpretacion": "Formulacion conceptual dX=dY*W^T; conv requiere col2im"})

    for record in layers:
        record["porcentaje_mac_forward"] = round(100 * record["mac_por_imagen_forward"] / total_mac, 4)
    params = sum(p.numel() for p in model.parameters())
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "cargas_por_capa.csv", layers)
    save_csv(output / "mapeo_gemm_entrenamiento.csv", gemms)
    summary = {
        "fuente_codigo": str(MODEL_SOURCE),
        "sha256_codigo": hashlib.sha256(MODEL_SOURCE.read_bytes()).hexdigest(),
        "modelo": "CNNCompleja(FP32)",
        "input_shape": [1, 1, 28, 28],
        "batch_para_gemm": args.batch,
        "parametros_totales": params,
        "mac_forward_por_imagen": total_mac,
        "mac_forward_por_lote": total_mac * args.batch,
        "mac_conv2_y_conv3_porcentaje": round(100 * sum(x["mac_por_imagen_forward"] for x in layers if x["capa"] in ("conv2", "conv3")) / total_mac, 4),
        "notas": [
            "Cuentas analiticas de MAC, no mediciones de ciclos ni tiempos.",
            "Se considera 1 multiplicacion-acumulacion (MAC) por termino de producto.",
            "No incluye ReLU, pooling, cuantizacion simulada, softmax, perdidas, sesgos ni optimizador.",
            "Las GEMM de convolucion son mapeos conceptuales im2col; el kernel real de PyTorch puede usar otro algoritmo.",
            "Los gradientes de convolucion necesitan reordenamiento/suma adicional (col2im).",
            "No se entreno ni se cargo dataset ni se midio RISC-V con este script.",
        ],
    }
    (output / "metodologia.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Arquitectura inspeccionada, sin entrenamiento | parametros={params:,} | batch={args.batch}")
    print(f"MAC forward/imagen: {total_mac:,} | MAC forward/lote: {total_mac * args.batch:,}")
    print("\nCapa     Entrada -> salida         MAC/imagen     Porcentaje")
    for x in layers:
        print(f"{x['capa']:8} {x['entrada_batch1']:>12} -> {x['salida_batch1']:<12} "
              f"{x['mac_por_imagen_forward']:>12,}     {x['porcentaje_mac_forward']:>6.2f}%")
    print(f"\nConv2+Conv3: {summary['mac_conv2_y_conv3_porcentaje']:.2f}% de los MAC del forward")
    print("\nFormas GEMM prioritarias por lote (M x K) @ (K x N):")
    for x in gemms:
        if x["fase"] == "forward" and x["capa"] in ("conv2", "conv3"):
            print(f"{x['capa']}: ({x['M']}x{x['K']}) @ ({x['K']}x{x['N']})")
    print("\nArchivos creados:")
    for name in ("cargas_por_capa.csv", "mapeo_gemm_entrenamiento.csv", "metodologia.json"):
        print(" -", output / name)


if __name__ == "__main__":
    main()
