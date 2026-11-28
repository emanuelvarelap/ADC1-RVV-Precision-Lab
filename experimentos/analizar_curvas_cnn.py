#!/usr/bin/env python3
"""Analiza CSV existentes de Fashion-MNIST, sin entrenar ni usar PyTorch.

Uso (desde la carpeta ADC1_RVV_precision_lab):
    python analizar_curvas_cnn.py

Entradas (creadas por entrenamiento_cnn_compleja.py):
    resultados/cnn_compleja_multisemilla/curvas_por_semilla.csv
    resultados/cnn_compleja_multisemilla/resumen_por_semilla.csv

Salidas:
    resultados/analisis/cnn_compleja/curvas_promedio.csv
    resultados/analisis/cnn_compleja/diferencias_pareadas.csv
    resultados/analisis/cnn_compleja/convergencia_por_semilla.csv
    resultados/analisis/cnn_compleja/reporte_analisis.md
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

BASE = Path(__file__).resolve().parents[1]
ENTRADA = BASE / "resultados/cnn_compleja_multisemilla"
SALIDA = BASE / "resultados/analisis/cnn_compleja"
MODOS = ("FP32", "FP16_sim", "INT8_QAT_sim")
UMBRALES = (0.80, 0.85, 0.88)


def leer_csv(ruta: Path, columnas: set[str]) -> list[dict[str, str]]:
    if not ruta.exists():
        raise SystemExit(f"No se encuentra: {ruta}\nComprueba que ya guardaste los CSV de la CNN multisemilla.")
    with ruta.open(newline="", encoding="utf-8-sig") as entrada:
        lector = csv.DictReader(entrada)
        if lector.fieldnames is None:
            raise SystemExit(f"Archivo vacío o sin encabezados: {ruta}")
        faltantes = columnas - set(lector.fieldnames)
        if faltantes:
            raise SystemExit(f"Faltan columnas en {ruta.name}: {', '.join(sorted(faltantes))}")
        return list(lector)


def guardar_csv(ruta: Path, filas: list[dict], columnas: list[str]) -> None:
    with ruta.open("w", newline="", encoding="utf-8") as salida:
        escritor = csv.DictWriter(salida, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def desviacion(valores: list[float]) -> float:
    return stdev(valores) if len(valores) > 1 else 0.0


def num(valor: float, decimales: int = 8) -> float:
    return round(valor, decimales)


def main() -> None:
    curvas = leer_csv(
        ENTRADA / "curvas_por_semilla.csv",
        {"semilla", "modo", "epoca", "loss_train", "loss_val", "acc_val"},
    )
    resumen = leer_csv(
        ENTRADA / "resumen_por_semilla.csv",
        {"semilla", "modo", "acc_test", "loss_test"},
    )
    # Para detectar duplicados o curvas incompletas.
    por_corrida: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for r in curvas:
        por_corrida[(int(r["semilla"]), r["modo"])].append(r)
    semillas = sorted({s for s, _ in por_corrida})
    esperadas = {(s, m) for s in semillas for m in MODOS}
    if set(por_corrida) != esperadas:
        raise SystemExit("Falta alguna combinación de semilla y precisión en curvas_por_semilla.csv")
    epocas = sorted({int(r["epoca"]) for r in curvas})
    for clave, filas in por_corrida.items():
        observadas = [int(r["epoca"]) for r in filas]
        if sorted(observadas) != epocas or len(observadas) != len(set(observadas)):
            raise SystemExit(f"La corrida {clave} tiene épocas incompletas o repetidas")

    SALIDA.mkdir(parents=True, exist_ok=True)
    # Curvas de promedio por época y variabilidad entre las semillas.
    curvas_media = []
    for modo in MODOS:
        for epoca in epocas:
            filas = [r for r in curvas if r["modo"] == modo and int(r["epoca"]) == epoca]
            item = {"modo": modo, "epoca": epoca, "semillas": len(filas)}
            for columna in ("loss_train", "loss_val", "acc_val"):
                valores = [float(r[columna]) for r in filas]
                item[f"{columna}_media"] = num(mean(valores))
                item[f"{columna}_desv_est"] = num(desviacion(valores))
            curvas_media.append(item)
    guardar_csv(SALIDA / "curvas_promedio.csv", curvas_media,
                ["modo", "epoca", "semillas"] +
                [f"{x}_{s}" for x in ("loss_train", "loss_val", "acc_val")
                 for s in ("media", "desv_est")])

    # Época de primera llegada a umbrales para cada corrida. Nunca interpretar
    # "no alcanzó" como época cero ni como la última época.
    convergencia = []
    for (semilla, modo), filas in sorted(por_corrida.items()):
        filas.sort(key=lambda r: int(r["epoca"]))
        item = {"semilla": semilla, "modo": modo}
        for umbral in UMBRALES:
            alcanzadas = [int(r["epoca"]) for r in filas if float(r["acc_val"]) >= umbral]
            item[f"primera_epoca_{int(umbral*100)}pct"] = min(alcanzadas) if alcanzadas else "no_alcanzo"
        convergencia.append(item)
    guardar_csv(SALIDA / "convergencia_por_semilla.csv", convergencia,
                ["semilla", "modo"] + [f"primera_epoca_{int(u*100)}pct" for u in UMBRALES])

    # Comparación pareada: mismas semillas y misma partición de datos.
    tests: dict[tuple[int, str], dict[str, str]] = {}
    for r in resumen:
        clave = (int(r["semilla"]), r["modo"])
        if clave in tests:
            raise SystemExit(f"Resumen duplicado: {clave}")
        tests[clave] = r
    if set(tests) != esperadas:
        raise SystemExit("El resumen de pruebas no incluye las mismas corridas que las curvas")
    pareadas = []
    for semilla in semillas:
        base = tests[(semilla, "FP32")]
        for modo in MODOS[1:]:
            actual = tests[(semilla, modo)]
            pareadas.append({
                "semilla": semilla,
                "modo": modo,
                "delta_exactitud_test_pp": num(100*(float(actual["acc_test"])-float(base["acc_test"]))),
                "delta_loss_test": num(float(actual["loss_test"])-float(base["loss_test"])),
            })
    guardar_csv(SALIDA / "diferencias_pareadas.csv", pareadas,
                ["semilla", "modo", "delta_exactitud_test_pp", "delta_loss_test"])

    # Reporte interpretativo sin inferir significación estadística.
    texto = [
        "# Análisis de curvas de aprendizaje — Fashion-MNIST", "",
        f"Corridas: {len(semillas)} semillas × {len(MODOS)} precisiones = {len(semillas)*len(MODOS)} entrenamientos.",
        f"Épocas por entrenamiento: {len(epocas)}. Dataset y pesos iniciales conforme al script original.", "",
        "**Alcance:** FP16 e INT8 son simulaciones en el *forward*, con pesos maestros y gradientes FP32. "
        "Ninguna cifra de este informe mide velocidad RVV ni memoria real de entrenamiento.", "",
        "## Exactitud en prueba", "",
        "| Modo | Media (%) | Desv. estándar entre semillas (pp) | Diferencia pareada media frente a FP32 (pp) |",
        "|---|---:|---:|---:|",
    ]
    for modo in MODOS:
        vals = [100*float(tests[(s, modo)]["acc_test"]) for s in semillas]
        if modo == "FP32":
            delta = "—"
        else:
            dif = [r["delta_exactitud_test_pp"] for r in pareadas if r["modo"] == modo]
            delta = f"{mean(dif):+.3f}"
        texto.append(f"| {modo} | {mean(vals):.3f} | {desviacion(vals):.3f} | {delta} |")
    texto += ["", "## Evolución de validación: primera y última época", "",
              "| Modo | Acc. primera (%) | Acc. última (%) | Loss primera | Loss última |",
              "|---|---:|---:|---:|---:|"]
    for modo in MODOS:
        first = next(r for r in curvas_media if r["modo"] == modo and r["epoca"] == epocas[0])
        last = next(r for r in curvas_media if r["modo"] == modo and r["epoca"] == epocas[-1])
        texto.append(f"| {modo} | {100*first['acc_val_media']:.2f} | {100*last['acc_val_media']:.2f} | "
                     f"{first['loss_val_media']:.4f} | {last['loss_val_media']:.4f} |")
    texto += ["", "## Época de primera llegada a cada umbral de exactitud de validación", "",
              "| Modo | Umbral | Corridas que lo alcanzaron | Media de época entre quienes lo alcanzaron |",
              "|---|---:|---:|---:|"]
    for modo in MODOS:
        for umbral in UMBRALES:
            clave = f"primera_epoca_{int(umbral*100)}pct"
            alcanzaron = [int(r[clave]) for r in convergencia
                          if r["modo"] == modo and r[clave] != "no_alcanzo"]
            promedio = f"{mean(alcanzaron):.2f}" if alcanzaron else "—"
            texto.append(f"| {modo} | {int(100*umbral)} % | {len(alcanzaron)}/{len(semillas)} | {promedio} |")
    texto += ["", "## Interpretación y limitaciones", "",
              "- Las comparaciones son pareadas por semilla. No podemos concluir superioridad ni equivalencia estadística con solo cinco semillas.",
              "- El momento de llegada a un umbral depende del umbral escogido y puede variar entre épocas.",
              "- Los datos muestran cómo evoluciona el aprendizaje, no cuántos ciclos utiliza un procesador RISC-V.",
              "- Para relacionarlos con RVV, el siguiente trabajo será extraer dimensiones de GEMM/convolución y medir kernels escalares/RVV sin reentrenar.",
              ""]
    (SALIDA / "reporte_analisis.md").write_text("\n".join(texto), encoding="utf-8")
    print("Análisis completado sin entrenamiento.\n")
    for line in texto[7:17]:
        print(line)
    print("\nArchivos creados:")
    for f in ("curvas_promedio.csv", "diferencias_pareadas.csv", "convergencia_por_semilla.csv", "reporte_analisis.md"):
        print(" -", SALIDA / f)


if __name__ == "__main__":
    main()
