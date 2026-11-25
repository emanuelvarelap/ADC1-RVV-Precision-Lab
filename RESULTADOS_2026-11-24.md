# Resultados experimentales - 24/11/2026

## Objetivo
Evaluar el procesamiento RISC-V escalar y RVV aplicado a operaciones matriciales derivadas de capas convolucionales de una CNN.

## Instrucciones ejecutadas en QEMU

| Implementacion | Conv2 | Conv3 |
|---|---:|---:|
| Escalar | 9031618 | 17833129 |
| RVV basica VLEN 256 | 5911954 | 11598431 |
| RVV optimizada VLEN 128 | 5724977 | 11217920 |
| RVV optimizada VLEN 256 | 5279177 | 10329752 |
| RVV optimizada VLEN 512 | 5056282 | 9885673 |

## Hallazgos
- La version RVV optimizada redujo el conteo total de instrucciones frente a la escalar aproximadamente 44.02% en Conv2 y 44.57% en Conv3 con VLEN 512.
- Al aumentar VLEN de 128 a 512 bits, las instrucciones vfmacc se redujeron un 75%.
- Las pruebas presentaron error maximo y RMSE iguales a cero respecto a la referencia escalar.
- Los resultados corresponden a bloques GEMM sinteticos asociados a convoluciones, no al entrenamiento completo.

## Limitaciones
- Los conteos incluyen instrucciones de inicializacion y bibliotecas.
- QEMU no representa ciclos ni tiempos de ejecucion de hardware RISC-V real.
- Los resultados FP16 e INT8 del entrenamiento corresponden a simulaciones de precision, no a ejecucion nativa RISC-V.

## Proximos pasos
1. Aislar los conteos de instrucciones de los kernels.
2. Evaluar operaciones de retropropagacion y calculo de gradientes.
3. Investigar una simulacion de ciclos y posible validacion fisica con Nexys 4 DDR.
