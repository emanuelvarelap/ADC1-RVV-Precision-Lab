#!/usr/bin/env python3
"""Crea SOLO guías de investigación en un laboratorio RVV existente.
No cambia código fuente, no mueve archivos y no ejecuta Git/GitHub.
"""
from pathlib import Path
import sys

root = Path.cwd()
if not (root / 'riscv/kernels/gemm_bloques_cnn.c').is_file():
    sys.exit('ERROR: ejecuta el script dentro de ADC1_RVV_precision_lab (falta riscv/kernels/gemm_bloques_cnn.c).')

files = {
'docs/ESTADO_ACTUAL.md': r'''# Estado de la investigación — RISC-V, RVV y aprendizaje de IA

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

- Kernels y pruebas: `riscv/kernels/gemm_bloques_cnn.c`, `probar_bloques_cnn.sh`, `matmul_riscv.c`, `matmul_riscv_optimized.c`.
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
''',
'docs/COORDINACION.md': r'''# Coordinación del trabajo — Simulaciones y FPGA

## Simulaciones — Emanuel (CachyOS)

**Material ya disponible:** `riscv/kernels/gemm_bloques_cnn.c`, scripts QEMU y Python, CSV de entrenamiento y contador de instrucciones.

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
''',
'docs/CONTRATO_EXPERIMENTAL_BORRADOR.md': r'''# Contrato experimental — BORRADOR (no es una arquitectura implementada)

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
''',
'hardware/tang_nano_9k/README.md': r'''# Investigación física — Tang Nano 9K

**Estado:** preparación técnica e investigación; no hay un procesador ni un acelerador de este proyecto implementado y validado todavía.

**Plataforma elegida:** Sipeed Tang Nano 9K, FPGA Gowin GW1NR-LV9QN88PC6/I5. No es una placa Xilinx. **Vivado no implementa ni programa directamente este dispositivo.**

## Herramientas para Windows

| Herramienta | Uso | Prioridad |
|---|---|---|
| [Gowin EDA / Programmer](https://www.gowinsemi.com/en/support/download_eda/) | Sintetizar, implementar, reportar recursos y programar la Tang Nano 9K | Necesaria |
| [Guía Sipeed de instalación](https://wiki.sipeed.com/hardware/en/tang/common-doc/install-the-ide.html) | Modelo del dispositivo, selección de edición, licencia, drivers | Necesaria |
| Git + VS Code | Control de versiones y edición de documentación/HDL | Necesaria |
| Icarus Verilog + GTKWave | Simulación de HDL sencillo y trazas, cuando se requieran | Opcional |
| [openFPGALoader](https://github.com/trabucayre/openFPGALoader) | Alternativa de programación, si es compatible con el entorno | Opcional |
| Toolchain GCC RISC-V para firmware | Compilar pruebas RV32I cuando exista un núcleo funcional | Posterior |

**Importante:** la edición específica de Gowin EDA y la licencia deben verificarse en las guías oficiales de la tarjeta y la versión descargada; no asumir que cualquier edición funciona.

## Referencias para estudiar antes de implementar

- [Tang Nano 9K — documentación oficial](https://wiki.sipeed.com/hardware/en/tang/Tang-Nano-9K/Nano-9K.html)
- [Instalar IDE y programador — Sipeed](https://wiki.sipeed.com/hardware/en/tang/common-doc/install-the-ide.html)
- [PicoRV32](https://github.com/YosysHQ/picorv32): núcleo RISC-V pequeño, configurable; **no es RVV**.
- [Documentación de extensión vectorial RISC-V](https://docs.riscv.org/reference/isa/unpriv/v-st-ext.html): comparación conceptual, no implica soporte en Tang.
- Proyecto anterior del taller: revisarlo como antecedente, sin copiar automáticamente su diseño a este repositorio.

## Ruta de investigación (sin comprometer una arquitectura)

**A — Entorno:** identificar la placa y el dispositivo, instalar Gowin, verificar programador, crear una prueba mínima de E/S y registrar evidencia.

**B — Alternativas de RV32I:** estudiar el procesador del taller y opciones abiertas como PicoRV32; documentar recursos, ROM/RAM, UART, forma de cargar programas y medición de ciclos.

**C — Viabilidad:** proponer un experimento de matrices pequeñas que pueda medirse físicamente; comparar soluciones escalares y aceleradas únicamente si el hardware es verificable.

**D — Validación:** entregar resultados, archivos fuente pertinentes, reporte de uso de FPGA y metodología reproducible.

## Cómo empezar en Windows

```powershell
git clone <URL-PRIVADA-DEL-REPOSITORIO>
cd ADC1-RVV-Precision-Lab
git switch -c research/tang-nano-9k
```

No ejecutar `git clone` hasta tener acceso como colaborador al repositorio privado. Registrar investigación en `BITACORA.md`, empezando por la instalación y prueba mínima; no añadir carpetas temporales del IDE ni archivos de licencia.
''',
'hardware/tang_nano_9k/BITACORA.md': r'''# Bitácora Tang Nano 9K

**Responsable:** por completar
**Estado:** sin pruebas físicas documentadas en este repositorio.

| Fecha | Objetivo | Herramientas / versión | Resultado verificable | Pendientes |
|---|---|---|---|---|
| — | Instalar entorno y detectar placa | — | — | — |

## Inventario por verificar

- Revisión exacta de placa y dispositivo seleccionados en Gowin.
- Versión de Windows, Gowin EDA / Programmer, drivers y licencia (no subir credenciales).
- Núcleo del taller anterior y dependencias Xilinx/Vivado que impedirían portarlo directamente.
- Recursos disponibles y estrategia reproducible para medir ciclos de una carga conocida.
''',
'simulaciones/README.md': r'''# Investigación de simulaciones — CachyOS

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
'''
}

created=[]; skipped=[]
for rel, body in files.items():
    p=root/rel
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        skipped.append(rel)
    else:
        p.write_text(body.rstrip()+"\n", encoding='utf-8')
        created.append(rel)

readme=root/'README.md'
start='<!-- GUIA_INVESTIGACION_COLABORATIVA -->'
links='''\n\n<!-- GUIA_INVESTIGACION_COLABORATIVA -->
## Guías de investigación compartidas

- [Estado experimental y límites de resultados](docs/ESTADO_ACTUAL.md)
- [Coordinación y reparto de investigación](docs/COORDINACION.md)
- [Hardware Tang Nano 9K: herramientas y referencias para Windows](hardware/tang_nano_9k/README.md)
- [Bitácora de hardware](hardware/tang_nano_9k/BITACORA.md)
- [Contrato experimental (borrador)](docs/CONTRATO_EXPERIMENTAL_BORRADOR.md)
- [Continuación de simulaciones](simulaciones/README.md)
'''
if readme.exists():
    original=readme.read_text(encoding='utf-8')
    if start not in original:
        readme.write_text(original.rstrip()+links, encoding='utf-8')
        created.append('README.md (sección añadida)')
else:
    readme.write_text('# ADC1-RVV-Precision-Lab\n\nLaboratorio de investigación RISC-V, RVV, CNN y validación física con Tang Nano 9K.\n'+links,encoding='utf-8')
    created.append('README.md (nuevo)')

print('Archivos creados:')
for f in created: print(' +',f)
if skipped:
    print('Archivos ya existentes que NO se modificaron:')
    for f in skipped: print(' =',f)
print('\nNo se han movido scripts, creado módulos RTL ni realizado commits/push.')
