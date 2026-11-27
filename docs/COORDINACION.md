# Coordinación del trabajo — Simulaciones y FPGA

## Simulaciones — Emanuel (CachyOS)

**Material ya disponible:** `gemm_bloques_cnn.c`, scripts QEMU y Python, CSV de entrenamiento y contador de instrucciones.

**Siguientes preguntas:** ¿qué GEMM aparecen en retropropagación?, ¿cuánto trabajo vectorial ejecutan?, ¿cuánto de los conteos QEMU corresponde al kernel y no al arranque?, ¿qué relación válida existe con convergencia/precisión de IA?

**Entregable de investigación:** código reproducible, salidas CSV/TXT, metodología y limitaciones. No se requiere FPGA para continuar.

## Hardware — Compañero (Windows + Tang Nano 9K)

**Material disponible:** tarjeta Tang Nano 9K, experiencia del Taller de Diseño Digital y acceso a material anterior (revisar compatibilidad y permisos antes de reutilizar código).

**Primera misión:** investigación y prueba del entorno, NO construcción inmediata de RVV o MAC.

**Preguntas iniciales:**

1. ¿Qué versión/edición de Gowin EDA y programador detectan correctamente la Tang Nano 9K en Windows?
2. ¿Qué recursos y reloj disponibles reportan las herramientas para el dispositivo exacto?
3. ¿Se puede reutilizar un RV32I del taller anterior? ¿Qué depende de Vivado/Xilinx?
4. ¿Conviene PicoRV32 u otro núcleo pequeño? ¿Qué periféricos mínimos harían falta?
5. ¿Cómo se medirían ciclos y se enviarían resultados sin confundir CPU, acelerador y periféricos?
6. ¿Qué experimento físico es viable sin afirmar falsamente soporte RVV?

**Entregable inicial:** bitácora `hardware/tang_nano_9k/BITACORA.md` con instalación, versión de herramienta, modelo de placa, prueba simple, recursos reportados y obstáculos. El diseño definitivo se decidirá después de esa revisión.

## Trabajo compartido en Git

- `main`: resultados revisados e integrados.
- Rama sugerida para investigación de simulación: `research/simulaciones`.
- Rama sugerida para investigación de hardware: `research/tang-nano-9k`.
- Cambios en carpetas propias; comunicar ajustes en interfaz o formato de datos.
- Pull Request y revisión antes de fusionar cambios relevantes.
- No agregar `.venv/`, datos descargados enormes, proyectos generados por Gowin, credenciales o licencias.
- Conservar archivos de salida reproducibles y resúmenes de resultados, no temporales binarios.

## Punto de encuentro

Acordar una multiplicación matricial pequeña reproducible y comparar corrección del resultado, instrucciones simuladas (si aplica), ciclos físicos y costo de implementación (LUT, BRAM, DSP). Las comparaciones escalar RV64GCV en QEMU vs RV32I en FPGA deberán describir explícitamente las diferencias de ISA y arquitectura.
