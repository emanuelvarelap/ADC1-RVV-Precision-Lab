# Contrato experimental — BORRADOR (no es una arquitectura implementada)

El propósito de este documento es definir **cómo comparar resultados**, no imponer la implementación del hardware.

## Primera prueba física propuesta

- GEMM pequeña de tamaño 4×4 u 8×8 (a confirmar tras revisar recursos).
- Entradas enteras `int8` con signo y acumulación exacta en `int32`, si se adopta INT8.
- Orden de matrices: filas contiguas (*row-major*) y dimensiones explícitas.
- Generar entradas deterministas desde Python y conservar una salida de referencia verificable.
- Validar igualdad elemento a elemento entre referencia y FPGA.
- Registrar: implementación, frecuencia real, ciclos desde inicio a fin, tamaño, formato numérico, LUT, registros, BRAM, DSP, herramienta/versión y observaciones.
- Ciclos medidos mediante contador de hardware o CSR verificado del procesador; no inferirlos únicamente de QEMU.

## Interpretación

Un acelerador propio INT8 en FPGA **no es RVV estándar**. Sería validación complementaria de procesamiento especializado. Para afirmar resultados RVV físicos habría que implementar y probar instrucciones compatibles con la extensión V.

**Decisiones abiertas:** procesador, tamaño GEMM, interfaz del bus, tipo de aceleración, generación de referencias, medición de tiempo, uso de PSRAM/BRAM. Registrar la decisión y su justificación cuando exista evidencia.
