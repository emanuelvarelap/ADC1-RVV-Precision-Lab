# Bloques GEMM para capas convolucionales CNN: ensayo funcional RISC-V

No sustituye los resultados de entrenamiento anteriores. Es un ensayo numérico independiente.

## Origen de dimensiones
Para la CNN Fashion-MNIST, usando la representación equivalente im2col y un lote de 128:
- Conv2: (100352 x 288) @ (288 x 64).
- Conv3: (25088 x 576) @ (576 x 64).

Para evitar simulaciones extensas en QEMU, se conservan K y N y se prueban solamente M=32 filas, con datos sintéticos reproducibles. Las matrices **no** contienen activaciones ni pesos aprendidos de la CNN.

## Ejecución en CachyOS, desde Fish
Colocar `gemm_bloques_cnn.c` y `probar_bloques_cnn.sh` dentro de `~/Documentos/ADC1_RVV_precision_lab`.

```fish
cd ~/Documentos/ADC1_RVV_precision_lab
bash probar_bloques_cnn.sh conv2 256 | tee bloques_conv2_vlen256.txt
bash probar_bloques_cnn.sh conv3 256 | tee bloques_conv3_vlen256.txt
```

El script recompila ejecutables, realiza una referencia escalar y comprueba dos variantes RVV (`basic`, `optimized`). Resultados: checksum, error máximo absoluto, RMSE, diferencias exactas, resultados fuera de tolerancia y valores no finitos. Un código de retorno no cero indica que alguna ejecución no pasó los criterios.

Se puede cambiar VLEN por 128 o 512 para pruebas funcionales adicionales, después de validar las primeras.

## Limitaciones
- La prueba no mide rendimiento ni ciclos de hardware. **No reportar tiempos de QEMU como speedup**.
- Todas las operaciones son FP32. FP16 e INT8 quedan para fases posteriores.
- Se prueban solamente productos matriciales con geometría derivada de la CNN, no la retropropagación ni el entrenamiento completo.
- Esta parte del código se validó con GCC nativo para la ruta escalar, pero la compilación cruzada RVV y la ejecución QEMU deben comprobarse en tu instalación (no estaban disponibles en el entorno de creación).
