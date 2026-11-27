# Investigación de simulaciones — CachyOS

**Importante:** los scripts existentes siguen en la **raíz** del repositorio para mantener las rutas que ya funcionan. Esta carpeta es documental, no una migración de código.

## Estado

- Entrenamiento de CNN Fashion-MNIST con FP32, FP16 simulada e INT8-QAT simulada y análisis multisemilla.
- GEMM sintética inspirada en Conv2 y Conv3, ejecutada escalar, RVV básica y RVV optimizada.
- Corrección numérica probada con VLEN 128, 256 y 512.
- Conteos dinámicos mediante `contador_qemu_rvv_v2.c`; ver `docs/ESTADO_ACTUAL.md`.

## Siguientes prioridades

1. Cargas GEMM conceptuales asociadas a gradientes de pesos y activaciones durante retropropagación.
2. Separar conteos del kernel de los de arranque/bibliotecas.
3. Analizar medición de ciclos mediante un modelo adecuado; no llamar speedup a porcentajes de instrucciones.
4. Acordar entradas y salidas verificables con la investigación en FPGA.

## Reglas de reproducibilidad

Documentar compilador, flags, QEMU, CPU/VLEN, dimensiones, datos de entrada y salida. Mantener distintos los experimentos con entrada sintética, inferencia, entrenamiento y validación física.
