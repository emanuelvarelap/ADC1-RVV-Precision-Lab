# Estado de la investigación — RISC-V, RVV y aprendizaje de IA

**Propósito:** estudiar el efecto de la precisión numérica y el procesamiento vectorial RISC-V en el costo de las operaciones de una CNN, sin confundir mejora del kernel con mejora de aprendizaje.

## Evidencia obtenida

### CNN Fashion-MNIST

- CNN de 458 570 parámetros. Partición: entrenamiento 12 000, validación 3 000, prueba 3 000 imágenes.
- Cinco semillas y ocho épocas por modo; 15 ejecuciones de entrenamiento.
- Exactitud media del conjunto de prueba: **FP32 88,280 % (±0,452 pp)**; **FP16 simulada 88,093 % (±0,307 pp)**; **INT8-QAT simulada 88,020 % (±0,298 pp)**.
- FP16/INT8 son simulaciones de precisión; no ejecución nativa de entrenamiento de baja precisión en RISC-V.
- Las capas Conv2 y Conv3 representan aproximadamente el **97,18 % de los MAC estimados del forward**, no del tiempo de entrenamiento completo.

### GEMM RISC-V bajo QEMU

Cargas *sintéticas* con dimensiones inspiradas en Conv2 y Conv3. Todas las configuraciones indicadas reportaron error máximo 0, RMSE 0 y diferencias exactas 0/2048 frente a la referencia para los datos usados.

| Implementación | Conv2 `(32×288)@(288×64)` | Conv3 `(32×576)@(576×64)` |
|---|---:|---:|
| Escalar RV64 | 9 031 618 | 17 833 129 |
| RVV básica, VLEN 256 | 5 911 954 | 11 598 431 |
| RVV optimizada, VLEN 128 | 5 724 977 | 11 217 920 |
| RVV optimizada, VLEN 256 | 5 279 177 | 10 329 752 |
| RVV optimizada, VLEN 512 | 5 056 282 | 9 885 673 |

Los valores son **instrucciones invitadas totales contadas por un complemento QEMU**, incluyendo arranque y bibliotecas. No son ciclos, tiempo físico ni consumo energético.

En RVV optimizada, `vfmacc.*` registradas para VLEN 128/256/512:

| Carga | 128 | 256 | 512 |
|---|---:|---:|---:|
| Conv2 | 147 456 | 73 728 | 36 864 |
| Conv3 | 294 912 | 147 456 | 73 728 |

Comparación escalar → RVV optimizada VLEN 512: reducción del conteo total de instrucciones ≈44,02 % (Conv2) y ≈44,57 % (Conv3). Al aumentar VLEN 128→512 las instrucciones `vfmacc` caen 75 %, porque cada instrucción procesa más elementos.

### Fuentes experimentales locales

- Kernels y pruebas: `gemm_bloques_cnn.c`, `probar_bloques_cnn.sh`, `matmul_riscv.c`, `matmul_riscv_optimized.c`.
- Instrumentación: `contador_qemu_rvv_v2.c`, `conteo_*.txt`.
- Entrenamiento: `entrenamiento_cnn_compleja.py`, `entrenamiento_cnn_multisemilla.py`, `resultados_cnn_compleja_multisemilla/`.
- Resúmenes: `analisis_cnn_compleja/`, `analisis_cnn_riscv/`, `RESULTADOS_2026-11-24.md`.
- Los programas existentes permanecen en la raíz del repositorio; no moverlos sin actualizar rutas y pruebas.

## Lo que NO está demostrado

1. No hay medición de ciclos de los kernels RVV en un modelo de microarquitectura ni hardware físico.
2. No se ha ejecutado la CNN completa en un procesador RVV.
3. No se ha medido retropropagación RISC-V ni una mejora de convergencia causada por RVV.
4. La Tang Nano 9K todavía no ha sido validada con un procesador RISC-V en este proyecto.

## Próximos experimentos

1. **Simulaciones:** cargas GEMM de gradientes de pesos y activaciones, basadas en backpropagation; aislar conteos por kernel.
2. **Hardware:** estudiar el flujo Gowin/Tang Nano 9K, comparar núcleos RV32I disponibles y medir una operación pequeña con ciclos físicos verificables.
3. **Integración:** acordar tipos, tamaños, matrices de entrada, salidas y formatos para comparación reproducible.
