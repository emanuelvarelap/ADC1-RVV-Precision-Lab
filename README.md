
# ADC1 - RISC-V Vectorial y Aprendizaje de IA

Investigación experimental sobre la influencia del procesamiento vectorial RISC-V (RVV) y la precisión numérica en la eficiencia computacional y el aprendizaje de redes neuronales.

**Curso:** Arquitectura de Computadores I
**Entorno de simulación:** CachyOS, Python, PyTorch y QEMU
**Plataforma de validación física:** Sipeed Tang Nano 9K (Gowin FPGA)

## 1. Objetivo

Estudiar cómo la precisión numérica (FP32, FP16 e INT8) y el procesamiento vectorial RISC-V influyen en:

- La exactitud y convergencia de una CNN.
- El costo de las multiplicaciones matriciales.
- La cantidad de instrucciones escalares y vectoriales.
- Los recursos y ciclos requeridos por una implementación física.

La investigación distingue entre resultados simulados, conteos de instrucciones y mediciones de hardware.

## 2. Estado actual

### Entrenamiento de inteligencia artificial

Se entrenó una CNN sobre Fashion-MNIST utilizando cinco semillas y tres configuraciones de precisión.

| Configuración | Exactitud promedio en prueba |
|---|---:|
| FP32 | 88.280 % |
| FP16 simulada | 88.093 % |
| INT8 QAT simulada | 88.020 % |

Las configuraciones FP16 e INT8 representan simulaciones de precisión, no entrenamiento nativo en hardware RISC-V.

### Procesamiento RISC-V

Se implementaron tres modalidades de multiplicación matricial:

1. RISC-V escalar.
2. RVV básica.
3. RVV optimizada mediante reutilización de registros.

Se evaluaron bloques representativos de Conv2 y Conv3 de la CNN.

| Implementación | Conv2: instrucciones | Conv3: instrucciones |
|---|---:|---:|
| Escalar | 9 031 618 | 17 833 129 |
| RVV optimizada, VLEN 128 | 5 724 977 | 11 217 920 |
| RVV optimizada, VLEN 256 | 5 279 177 | 10 329 752 |
| RVV optimizada, VLEN 512 | 5 056 282 | 9 885 673 |

Todas las pruebas funcionales de estos bloques reportaron error máximo y RMSE iguales a cero respecto a la referencia escalar.

**Importante:** los conteos de QEMU incluyen instrucciones de inicialización y bibliotecas. No representan ciclos, consumo energético ni velocidad real del procesador.

## 3. Organización del equipo

### Simulaciones - CachyOS

Responsabilidades:

- Continuar los experimentos con QEMU.
- Analizar el impacto de VLEN.
- Estudiar FP32, FP16 e INT8.
- Evaluar operaciones de retropropagación.
- Analizar convergencia y exactitud de la CNN.

Los scripts originales permanecen en la raíz del repositorio.

### Validación física - Windows

Plataforma definitiva: Tang Nano 9K.

Líneas de investigación:

- Configuración de Gowin EDA.
- Estudio de núcleos RISC-V compatibles.
- Revisión de trabajos anteriores del Taller de Diseño Digital.
- Evaluación de operaciones matriciales en FPGA.
- Posibles métodos para medir ciclos y utilización de recursos.
- Estudio de la viabilidad de aceleración INT8 o vectorial.

**No se ha seleccionado ni implementado todavía una arquitectura de aceleración física.**

Vivado corresponde al entorno Xilinx y no implementa directamente diseños para la FPGA Gowin de la Tang Nano 9K.

## 4. Documentación

- [Estado actual de los experimentos](docs/ESTADO_ACTUAL.md)
- [Coordinación del equipo](docs/COORDINACION.md)
- [Contrato experimental provisional](docs/CONTRATO_EXPERIMENTAL_BORRADOR.md)
- [Herramientas e investigación de la Tang Nano 9K](hardware/tang_nano_9k/README.md)
- [Bitácora de hardware](hardware/tang_nano_9k/BITACORA.md)
- [Continuación de las simulaciones](simulaciones/README.md)

## 5. Reproducción de pruebas en QEMU

Para validar Conv2 y Conv3 con VLEN de 256 bits:

```bash
bash probar_bloques_cnn.sh conv2 256
bash probar_bloques_cnn.sh conv3 256
```

Para experimentar con VLEN, se pueden utilizar 128, 256 o 512 bits como segundo argumento.

La instrumentación dinámica se realiza mediante el complemento `contador_qemu_rvv_v2.c`, que debe compilarse para el sistema anfitrión.

## 6. Próximas investigaciones

1. Operaciones matriciales asociadas a la retropropagación.
2. Separación de los conteos exclusivos de cada kernel.
3. Estudio de FP16 e INT8 ejecutados en RISC-V.
4. Evaluación de ciclos mediante simulación microarquitectónica.
5. Investigación de viabilidad y posterior validación en Tang Nano 9K.
6. Integración de resultados en el paper IEEE.

## 7. Limitaciones

La reducción de instrucciones no implica una reducción proporcional del tiempo de ejecución.

Una implementación de aceleración matricial propia no constituye automáticamente una implementación de RVV estándar.

La convergencia y exactitud de la CNN se evaluaron en un entorno diferente del utilizado para las pruebas de instrucciones RISC-V.

La validación física continúa pendiente.
