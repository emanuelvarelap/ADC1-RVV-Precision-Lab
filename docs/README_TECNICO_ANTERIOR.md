# ADC1 — RISC-V vectorial, precisión numérica y aprendizaje de IA

**Investigación experimental | Arquitectura de Computadores I**
**Simulación:** CachyOS / Python / PyTorch / RISC-V GNU / QEMU
**Validación física prevista:** Sipeed Tang Nano 9K (FPGA Gowin GW1NR-9C)
**Estado:** simulaciones funcionales y conteos de instrucciones completados; retropropagación y validación física en desarrollo.

## 1. Pregunta central de investigación

> **¿Cuánto podemos reducir el costo computacional de las operaciones de entrenamiento utilizando RISC-V vectorial y precisión reducida, y qué efecto tiene eso sobre la calidad del aprendizaje?**

Buscamos estudiar **dos efectos distintos y luego relacionarlos**:

1. **Calidad de aprendizaje:** convergencia, pérdida (*loss*) y exactitud de redes neuronales al utilizar FP32, FP16 e INT8 (con precisiones reducidas simuladas donde se indique).
2. **Costo computacional:** instrucciones, cargas/escrituras, ciclos, uso de memoria y recursos físicos necesarios para ejecutar las operaciones matriciales del entrenamiento.

**Hipótesis de trabajo:** la cuantización controlada y la reutilización de datos/registros pueden reducir el costo de las operaciones de aprendizaje sin una pérdida grande de exactitud **en determinadas redes, formatos y condiciones**. Esto debe comprobarse; no se presupone que funcione para cualquier CNN.

### Tres niveles de evidencia (no intercambiables)

| Nivel | Plataforma | Qué permite demostrar | Qué **no** demuestra |
|---|---|---|---|
| Aprendizaje | PyTorch en PC | Exactitud, pérdida y convergencia bajo las configuraciones ensayadas | Rendimiento de hardware RISC-V |
| Arquitectura funcional | QEMU RISC-V | Corrección de kernels, uso de instrucciones RVV y conteos dinámicos | Ciclos, energía o *speedup* de una CPU física |
| Implementación física | Tang Nano 9K | Ciclos reales de un circuito implementado, frecuencia y recursos LUT/FF/BRAM/DSP | Rendimiento de RVV estándar si se usa un acelerador propio |

## 2. Qué se investigó y qué se obtuvo

### 2.1 Entrenamiento de CNN: FP32 vs. FP16/INT8 simuladas

Entrenamos una CNN de **458 570 parámetros** con Fashion-MNIST (12 000 ejemplos de entrenamiento, 3 000 de validación, 3 000 de prueba), **8 épocas y 5 semillas** por configuración: 15 entrenamientos.

| Configuración | Exactitud media de prueba | Variabilidad entre semillas | Diferencia de medias vs. FP32 |
|---|---:|---:|---:|
| FP32 | **88,280 %** | ±0,452 puntos porcentuales | Referencia |
| FP16 simulada | 88,093 % | ±0,307 pp | −0,187 pp |
| INT8 QAT simulada | 88,020 % | ±0,298 pp | −0,260 pp |

**Resultado respaldado:** en estos ensayos, las precisiones reducidas simuladas mantuvieron exactitudes próximas a FP32 y trayectorias de convergencia similares. **No afirmamos equivalencia estadística**, que INT8 siempre aprende igual ni que entrenamos nativamente con instrucciones FP16/INT8. Los gradientes y pesos maestros del entrenamiento no equivalen a un motor de entrenamiento INT8 puro.

El almacenamiento **nominal de pesos** sería 1 834 280 bytes en FP32, 917 140 en FP16 y 458 570 en INT8 (sin contar escalas, otros estados ni memoria efectiva de entrenamiento). Esto no representa una reducción medida de RAM total ni de energía.

Archivos principales: `entrenamiento_cnn_compleja.py`, `entrenamiento_cnn_multisemilla.py`, `analizar_curvas_cnn.py`, `analisis_cnn_compleja/`, `resultados_cnn_compleja_multisemilla/` y `precision_digits.py` (experimento previo con MLP).

### 2.2 Identificación de las operaciones de mayor costo

El perfil analítico de la CNN indicó **22 304 512 MAC por imagen en el forward**. Conv2 y Conv3 acumulan aproximadamente **97,18 % de los MAC estimados del forward** (Conv2: 64,79 %; Conv3: 32,39 %). No representa necesariamente el mismo porcentaje del tiempo de ejecución, de la retropropagación ni del consumo energético.

Para el laboratorio arquitectónico construimos **bloques GEMM sintéticos** relacionados con esas capas:

| Bloque | Producto matricial | MAC matemáticos | Elementos de salida |
|---|---|---:|---:|
| Conv2 | `(32×288) × (288×64)` | 589 824 | 2 048 |
| Conv3 | `(32×576) × (576×64)` | 1 179 648 | 2 048 |

Estos bloques **no son la ejecución completa** de las convoluciones ni del entrenamiento PyTorch. Permiten aislar y comparar una operación representativa de su carga aritmética.

Fuentes locales: `perfil_cnn_riscv.py`, `analisis_cnn_riscv/`, `gemm_bloques_cnn.c` y `probar_bloques_cnn.sh`.

### 2.3 Kernels RISC-V y optimización aplicada

Se implementaron tres caminos, compilados y ejecutados en QEMU:

| Variante | Descripción |
|---|---|
| **Escalar** | Núcleo de multiplicación matricial RV64GC; autovectorización deshabilitada. |
| **RVV básica** | Núcleo con instrucciones vectoriales explícitas, pero con cargas y escrituras frecuentes de acumuladores parciales. |
| **RVV optimizada** | Núcleo RVV que mantiene el acumulador parcial en registros vectoriales durante el bucle de reducción `k`, y lo escribe al terminar dicho producto parcial. |

#### ¿En qué consistió exactamente la optimización?

En el cálculo de una matriz `C = A × B`, cada resultado suma productos sobre la dimensión `k`:

\[
C_{i,j} = \sum_k A_{i,k} B_{k,j}
\]

La **versión básica** realizaba, de forma repetida durante la acumulación, operaciones conceptualmente equivalentes a:

```text
para cada fila i y bloque de columnas j:
    para cada k:
        cargar el acumulador parcial de C
        cargar vector de B[k, j:j+VL]
        aplicar FMA vectorial con A[i,k]
        escribir acumulador parcial a C
```

La **versión optimizada** reordena la vida útil del acumulador:

```text
para cada fila i y bloque de columnas j:
    configurar VL
    acumulador_vectorial = 0
    para cada k:
        cargar vector de B[k, j:j+VL]
        aplicar FMA vectorial con A[i,k] y acumulador_vectorial
    escribir acumulador_vectorial a C una sola vez
```

**Efecto esperado:** menos cargas/escrituras de resultados parciales y menos reconfiguraciones vectoriales, **sin reducir los MAC matemáticos**. El beneficio depende también del compilador, distribución de los datos, accesos a memoria y microarquitectura. La descripción es conceptual; el código fuente real es la referencia exacta.

### 2.4 Validación funcional

Se probaron ambas capas con versiones escalar, RVV básica y RVV optimizada y VLEN de **128, 256 y 512 bits**. En las entradas sintéticas ensayadas:

- **Error máximo:** 0 frente a la referencia escalar.
- **RMSE:** 0.
- **Diferencias exactas:** 0/2048 elementos.
- **Valores no finitos:** 0.

Esto respalda la **corrección en los casos probados**, no una demostración formal para todas las entradas o dimensiones.

Reproducir en CachyOS:

```bash
bash probar_bloques_cnn.sh conv2 256
bash probar_bloques_cnn.sh conv3 256
# Sustituir 256 por 128 o 512 para estudiar VLEN.
```

### 2.5 Conteos de instrucciones dinámicas mediante complemento de QEMU

Creamos `contador_qemu_rvv_v2.c` para contabilizar instrucciones invitadas y ciertas familias RVV/eventos de memoria. **Los conteos incluyen arranque y bibliotecas**; no deben presentarse como conteos exclusivos del kernel ni como ciclos reales.

| Configuración | Conv2: instrucciones | Conv3: instrucciones |
|---|---:|---:|
| Escalar | 9 031 618 | 17 833 129 |
| RVV básica, VLEN 256 | 5 911 954 | 11 598 431 |
| RVV optimizada, VLEN 128 | 5 724 977 | 11 217 920 |
| RVV optimizada, VLEN 256 | 5 279 177 | 10 329 752 |
| RVV optimizada, VLEN 512 | **5 056 282** | **9 885 673** |

**Comparación escalar → RVV optimizada con VLEN 512:** reducción de **44,02 %** en Conv2 y **44,57 %** en Conv3 del número total de instrucciones invitadas. **Comparación RVV básica → RVV optimizada con VLEN 256:** **10,70 %** en Conv2 y **10,94 %** en Conv3.

#### Evidencia de la reducción de accesos a acumuladores (VLEN 256)

| Instrucción RVV | Conv2 básica → optimizada | Conv3 básica → optimizada |
|---|---:|---:|
| `vle32.v` (cargas) | 147 456 → 73 984 | 294 912 → 147 712 |
| `vse32.v` (escrituras) | 73 728 → 256 | 147 456 → 256 |
| `vfmacc.*` (multiplicar/acumular) | 73 728 → 73 728 | 147 456 → 147 456 |
| `vsetvl*` (configurar longitud) | 74 224 → 761 | 147 957 → 766 |

La optimización **conservó la cantidad de instrucciones FMA vectoriales para cada VLEN**, pero eliminó la gran mayoría de escrituras de acumuladores parciales.

#### Efecto de VLEN en la versión optimizada

| VLEN | Elementos FP32 por registro, LMUL=1 | `vfmacc` Conv2 | `vfmacc` Conv3 |
|---|---:|---:|---:|
| 128 | 4 | 147 456 | 294 912 |
| 256 | 8 | 73 728 | 147 456 |
| 512 | 16 | 36 864 | 73 728 |

Al pasar de 128 a 512 bits, se redujeron **75 %** las instrucciones `vfmacc` y aproximadamente **11,68 % / 11,88 %** las instrucciones totales de Conv2/Conv3. **Más VLEN no equivale automáticamente a más operaciones por ciclo**, menor energía o ejecución más rápida: eso requiere un modelo temporal o hardware.

Registros: `conteo_*.txt`, `bloques_*.txt` y `RESULTADOS_2026-11-24.md`.

## 3. Qué podemos afirmar y qué aún NO

**Afirmaciones sustentadas por nuestro laboratorio:**

- Las configuraciones de precisión reducida **simuladas** ofrecieron exactitudes cercanas a FP32 en esta CNN y sus cinco semillas.
- Los bloques GEMM RVV evaluados conservaron los resultados de referencia en los casos de prueba.
- La reutilización del acumulador vectorial redujo marcadamente cargas, escrituras y conteos dinámicos de instrucciones.
- Un VLEN mayor redujo la cantidad de instrucciones vectoriales necesarias para los mismos MAC en estos kernels.

**Aún no demostrado:** que RVV acelere en esa proporción el entrenamiento completo; que la CNN aprenda mejor; que FP16/INT8 nativos en RISC-V reduzcan ciclos/energía; o que la Tang Nano 9K implemente RVV estándar. Las diferencias entre configuraciones de precisión no demuestran equivalencia estadística ni generalización a otras redes.

## 4. Estrategia para resultados útiles con una FPGA pequeña: Tang Nano 9K

### 4.1 Recursos y restricciones

Placa escogida: **Sipeed Tang Nano 9K**, FPGA **Gowin GW1NR-9C**. Recursos nominales de referencia: **8 640 LUT4**, **6 480 flip-flops**, **468 Kbits de BSRAM** (unos 58,5 KiB) y **20 multiplicadores DSP de 18×18 bits**. La disponibilidad efectiva depende de los módulos que implemente el diseño; no asumir que se pueden dedicar todos los recursos a una unidad MAC.

**Windows:** el flujo nativo es **Gowin EDA** y su programador, **no Vivado**. Es posible reutilizar conocimientos, RTL genérico y testbenches del Taller de Diseño Digital; proyectos, IP y restricciones específicas de Xilinx no son portables directamente.

- [Tang Nano 9K — documentación oficial Sipeed](https://wiki.sipeed.com/hardware/en/tang/Tang-Nano-9K/Nano-9K.html)
- [Guía Sipeed: instalación de IDE en Windows](https://wiki.sipeed.com/hardware/en/tang/common-doc/get_started/install-the-ide.html)
- [Especificaciones oficiales Sipeed (PDF)](https://dl.sipeed.com/fileList/TANG/Nano%209K/1_Specification/Sipeed_Tang_nano_9K_Datasheet_ENV1.0.pdf)
- [PicoRV32, núcleo RISC-V pequeño como referencia (no seleccionado)](https://github.com/YosysHQ/picorv32)
- [Especificación oficial de RVV 1.0](https://docs.riscv.org/reference/isa/unpriv/v-st-ext)

### 4.2 Decisión de alcance: medir antes que construir una RVV completa

**Primera ruta recomendada (pocos recursos, alta trazabilidad):** implementar una multiplicación matricial pequeña con **INT8 × INT8 → acumulación INT32**, y comparar en la **misma Tang Nano 9K**, bajo condiciones equivalentes:

1. **Referencia secuencial:** un MAC o una unidad que calcule un producto/acumulación por paso de control.
2. **Alternativa con paralelismo moderado:** 2 o 4 MAC trabajando en paralelo, si LUT/DSP/BRAM y el ancho de banda interno lo permiten.
3. **Opcional:** integrar al procesador RV32I si el coste de integración está justificado; no bloquear las primeras mediciones por esa tarea.

**Esto NO es una implementación RVV estándar.** Es una validación física complementaria de la relación entre paralelismo, memoria, precisión y costo de operaciones usadas en IA. La investigación de RVV sigue siendo responsabilidad de los experimentos RISC-V/QEMU.

### 4.3 Experimento mínimo que realmente aportaría evidencia

**Primera matriz:** `8×8` o `16×16`, con valores INT8 controlados y **acumulador INT32**. El tamaño no importa tanto como medir bien. Si hay capacidad, aumentar la dimensión después. Mantener ambas implementaciones con los **mismos tensores, resultado esperado, reloj objetivo, formato y protocolo de prueba**.

Se deben registrar los siguientes datos, sin inventar números antes de implementar:

| Métrica | Cómo obtenerla | Por qué importa |
|---|---|---|
| Corrección del resultado | Comparar salida bit a bit con una referencia INT32 generada en Python | Valida el cálculo |
| Ciclos de cómputo | Contador de hardware entre `start` y `done` | Costo temporal real del circuito |
| Frecuencia realmente lograda | Reporte de *timing* del proyecto implementado | Permite convertir ciclos a tiempo |
| Tiempo | `ciclos / frecuencia` | Permite comparar latencia |
| Rendimiento | `MAC / ciclos` y `MAC/s` | Mide capacidad útil |
| Recursos | LUT, FF, BSRAM y DSP de reportes Gowin | Mide coste del paralelismo |
| Transferencias | Contar cargas y escrituras si se implementa instrumentación | Identifica limitaciones de memoria |

Para una comparación justa separar, si es posible, **transferencia de datos por UART**, **preparación/carga** y **cómputo puro**. Nunca usar el tiempo total de comunicación USB para describir la latencia del MAC.

**Resultado interesante incluso sin ganar velocidad:** cuantificar el intercambio entre paralelismo, ciclos, frecuencia y ocupación de recursos, por ejemplo MAC/ciclo/DSP o MAC/s por LUT. Un diseño con menos ciclos puede utilizar más recursos o reducir la frecuencia máxima.

### 4.4 Cómo conectamos la Tang Nano con la CNN REAL

Para evitar que la FPGA se convierta en un proyecto desconectado de IA:

1. **Simulaciones:** exportar desde PyTorch bloques reales o reproducibles de **activaciones, pesos y gradientes**, con una referencia de cuantización documentada (escala, redondeo, saturación y tipo de acumulación).
2. **Tang Nano:** ejecutar **el mismo bloque INT8** y contrastar cada resultado con la referencia de Python.
3. **Entrenamiento:** evaluar en QEMU u otro entorno las multiplicaciones asociadas con **gradientes de pesos** y **gradientes de activaciones**, no solo el forward. A nivel GEMM conceptual: `Y=XW`, `dW=Xᵀ·dY`, `dX=dY·Wᵀ` (para convoluciones se requieren transformaciones y tratamiento adicional de bordes/col2im).
4. **Síntesis científica:** reunir **costo del cálculo** (ciclos, instrucciones, memoria, recursos) y **calidad del aprendizaje** (curvas de loss, exactitud), explicando que provienen de plataformas distintas a menos que se ejecute entrenamiento real en la FPGA.

Una opción conservadora es **mantener el entrenamiento y la actualización de pesos en el PC**, y usar la FPGA como ejecutor físico de bloques representativos. Esto **no debe presentarse como entrenamiento íntegramente acelerado en FPGA**.

### 4.5 Criterios para decidir si profundizamos hacia RISC-V o RVV físicos

Priorizar una implementación de RV32I solo cuando tengamos: herramienta Gowin funcionando, testbench aprobado, un bloque MAC medido y un análisis de recursos. Un diseño RV32I no incluye automáticamente extensiones `M`, `F` o `V` y **no ejecutará nuestros binarios RV64GCV**. Una implementación completa de RVV con FP32 no es objetivo inicial realista para los recursos limitados de esta placa.

## 5. Plan de trabajo paralelo y evidencia esperada

| Fase | Simulaciones (CachyOS) | Hardware (Windows / Tang Nano 9K) | Resultado integrable al paper |
|---|---|---|---|
| **A. Confirmar referencia** | Mantener CSV, semillas, códigos y resultados QEMU verificables | Confirmar placa, IDE, pinout, programador y reloj | Metodología reproducible |
| **B. Retropropagación** | Implementar GEMM conceptual para `dW` y `dX` y validar numéricamente | Investigar formatos de entrada/salida y presupuesto LUT/DSP/BRAM | Cargas representativas del aprendizaje |
| **C. INT8 común** | Generar vectores cuantizados y resultados de referencia, incluidos casos extremos | Simular RTL INT8 con acumulación INT32 y comparar resultados | Corrección y reglas de precisión compartidas |
| **D. Medición física** | Aislar instrucciones del kernel y comparar carga aritmética | Probar 1 MAC vs. 2/4 MAC, medir ciclos, tiempo, fmax y recursos | Relación costo–paralelismo–precisión |
| **E. Integración** | Correlacionar con exactitud, loss y convergencia de la CNN | Documentar limitaciones del hardware y trazabilidad de datos | Conclusiones defendibles, no extrapolaciones |

### Definición de «resultado exitoso»

No es necesario entrenar una CNN completa dentro de una FPGA pequeña para aportar un hallazgo. Un buen resultado sería demostrar que, **para un bloque derivado del entrenamiento real**, podemos mantener la salida numérica correcta bajo una cuantización definida y medir una mejora o compromiso **reproducible** en ciclos, rendimiento por recurso o tráfico de datos. Debe reportarse también si una configuración empeora o no cabe en la FPGA.

## 6. Organización del repositorio y colaboración

Se mantienen los scripts actuales en la **raíz** para no romper rutas. No mover ni reescribir los kernels comprobados sin una razón técnica.

```text
ADC1_RVV_precision_lab/
├── README.md                          # Esta síntesis y dirección de investigación
├── RESULTADOS_2026-11-24.md           # Registro de resultados de QEMU
├── gemm_bloques_cnn.c                 # Kernels escalar, RVV básica y optimizada
├── probar_bloques_cnn.sh             # Pruebas Conv2/Conv3 + VLEN
├── contador_qemu_rvv_v2.c            # Instrumentación QEMU
├── entrenamiento_cnn_compleja.py     # Experimento de aprendizaje
├── perfil_cnn_riscv.py               # Perfil de cargas de la CNN
├── analisis_cnn_compleja/            # Curvas y análisis
├── analisis_cnn_riscv/               # Cargas y mapeos GEMM
├── docs/
│   ├── ESTADO_ACTUAL.md
│   ├── COORDINACION.md
│   └── CONTRATO_EXPERIMENTAL_BORRADOR.md
├── simulaciones/README.md            # Trabajo pendiente en QEMU / IA
└── hardware/tang_nano_9k/
    ├── README.md                      # Herramientas Windows y referencias FPGA
    └── BITACORA.md                    # Registro de pruebas y decisiones
```

**Ramas sugeridas**: `feat/sim-backprop` (simulaciones) y `feat/hw-tang-investigacion` (hardware). Trabajar con commits pequeños y Pull Requests; no mezclar RTL de hardware con kernels QEMU en el mismo cambio salvo una interfaz experimental expresamente acordada.

**No subir** `.venv/`, ejecutables compilados, claves/licencias del IDE, archivos de configuración personales ni conjuntos de datos descargados innecesarios. Sí conservar código fuente, scripts de reproducción, CSV pequeños, configuración y reportes finales de experimentos.

## 7. Qué falta para responder la pregunta central

- [x] Comparar calidad del aprendizaje en FP32, FP16 simulada e INT8 simulada.
- [x] Identificar capas de mayor costo aritmético del forward.
- [x] Implementar y validar GEMM escalar, RVV básica y optimizada.
- [x] Medir conteos dinámicos de instrucciones y el efecto de VLEN.
- [ ] **Implementar y validar GEMM de retropropagación `dW` y `dX`** (siguiente prioridad de simulación).
- [ ] **Aislar conteos exclusivamente del kernel** y caracterizar mejor el costo de memoria.
- [ ] Ejecutar formatos reducidos con semántica documentada en RISC-V, no solo simularlos en PyTorch.
- [ ] Obtener tiempos/ciclos de una implementación física y reportar recursos.
- [ ] Integrar vectores comunes Python ↔ FPGA (misma cuantización y referencia).
- [ ] Redactar el paper IEEE diferenciando evidencia demostrada, hipótesis y limitaciones.

**Próxima tarea inmediata recomendada**: desde simulaciones, generar bloques representativos de `dW` y `dX` y preparar vectores INT8 de referencia; desde hardware, verificar que la Tang Nano 9K pueda ejecutar y medir un MAC INT8 correcto bajo Gowin, sin diseñar todavía un coprocesador RVV completo.

---

### Referencias técnicas principales

1. [RISC-V Vector Extension 1.0 — especificación ratificada](https://docs.riscv.org/reference/isa/unpriv/v-st-ext).
2. [Sipeed — Tang Nano 9K](https://wiki.sipeed.com/hardware/en/tang/Tang-Nano-9K/Nano-9K.html).
3. [Sipeed — instalación del entorno Gowin](https://wiki.sipeed.com/hardware/en/tang/common-doc/get_started/install-the-ide.html).
4. [Sipeed — Tang Nano 9K Datasheet](https://dl.sipeed.com/fileList/TANG/Nano%209K/1_Specification/Sipeed_Tang_nano_9K_Datasheet_ENV1.0.pdf).
5. [PicoRV32 — referencia de CPU RISC-V pequeña](https://github.com/YosysHQ/picorv32).

*Nota de alcance:* todos los números de QEMU y exactitud provienen de los registros del laboratorio; las capacidades nominales de la FPGA proceden de Sipeed. Cualquier resultado nuevo deberá acompañarse de su código, parámetros, datos, método de medición y limitaciones.
