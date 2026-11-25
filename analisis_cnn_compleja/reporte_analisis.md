# Análisis de curvas de aprendizaje — Fashion-MNIST

Corridas: 5 semillas × 3 precisiones = 15 entrenamientos.
Épocas por entrenamiento: 8. Dataset y pesos iniciales conforme al script original.

**Alcance:** FP16 e INT8 son simulaciones en el *forward*, con pesos maestros y gradientes FP32. Ninguna cifra de este informe mide velocidad RVV ni memoria real de entrenamiento.

## Exactitud en prueba

| Modo | Media (%) | Desv. estándar entre semillas (pp) | Diferencia pareada media frente a FP32 (pp) |
|---|---:|---:|---:|
| FP32 | 88.280 | 0.452 | — |
| FP16_sim | 88.093 | 0.307 | -0.187 |
| INT8_QAT_sim | 88.020 | 0.298 | -0.260 |

## Evolución de validación: primera y última época

| Modo | Acc. primera (%) | Acc. última (%) | Loss primera | Loss última |
|---|---:|---:|---:|---:|
| FP32 | 78.75 | 89.14 | 0.5878 | 0.3102 |
| FP16_sim | 79.04 | 89.11 | 0.5707 | 0.3133 |
| INT8_QAT_sim | 79.60 | 89.23 | 0.5608 | 0.3094 |

## Época de primera llegada a cada umbral de exactitud de validación

| Modo | Umbral | Corridas que lo alcanzaron | Media de época entre quienes lo alcanzaron |
|---|---:|---:|---:|
| FP32 | 80 % | 5/5 | 1.80 |
| FP32 | 85 % | 5/5 | 2.80 |
| FP32 | 88 % | 5/5 | 5.80 |
| FP16_sim | 80 % | 5/5 | 1.80 |
| FP16_sim | 85 % | 5/5 | 2.80 |
| FP16_sim | 88 % | 5/5 | 5.80 |
| INT8_QAT_sim | 80 % | 5/5 | 1.60 |
| INT8_QAT_sim | 85 % | 5/5 | 2.60 |
| INT8_QAT_sim | 88 % | 5/5 | 5.60 |

## Interpretación y limitaciones

- Las comparaciones son pareadas por semilla. No podemos concluir superioridad ni equivalencia estadística con solo cinco semillas.
- El momento de llegada a un umbral depende del umbral escogido y puede variar entre épocas.
- Los datos muestran cómo evoluciona el aprendizaje, no cuántos ciclos utiliza un procesador RISC-V.
- Para relacionarlos con RVV, el siguiente trabajo será extraer dimensiones de GEMM/convolución y medir kernels escalares/RVV sin reentrenar.
