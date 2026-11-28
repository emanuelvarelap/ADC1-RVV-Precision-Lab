# ADC1 — RISC-V vectorial, precisión y aprendizaje de IA

Laboratorio experimental de Arquitectura de Computadores I. Estudia la
convergencia de CNN bajo FP32 y precisiones reducidas simuladas, y el
conteo de instrucciones invitadas para kernels RISC-V escalares y RVV.

## Navegación

- `experimentos/`: entrenamiento CNN, cuantización, exportación y análisis Python.
- `riscv/kernels/`: kernels C de GEMM en FP32 e INT8.
- `riscv/qemu/`: complementos de conteo de instrucciones QEMU.
- `riscv/pruebas/`: scripts para compilar y verificar kernels.
- `resultados/gradientes_multisemilla/`: curvas y resumen de cinco semillas.
- `resultados/backprop/`: comparaciones de precisión y conteos QEMU.
- `resultados/analisis/`: análisis derivados de la CNN.
- `resultados/riscv_legacy/`: conteos y registros de etapas anteriores.
- `hardware/`: documentación de la Tang Nano 9K; desarrollo FPGA en rama separada.
- `docs/`: metodología, coordinación e informe técnico histórico.
- `scripts/`: utilidades adicionales.

## Reproducción desde la raíz del repositorio

Se requiere Python con PyTorch y NumPy para los entrenamientos, y QEMU
más compilador cruzado RISC-V para los kernels.

```bash
python experimentos/backprop_gemm_cnn.py
python experimentos/exportar_backprop_riscv.py
bash riscv/pruebas/probar_backprop_rvv.sh conv2 grad_pesos_dW 256
bash riscv/pruebas/probar_bloques_cnn.sh conv2 256
```

Los scripts se ejecutan **desde la raíz**. Los archivos `.bin` se generan
localmente; no se incluyen en Git debido a que pueden regenerarse.

## Resultados clave

- CNN Fashion-MNIST, cinco semillas: exactitud FP32 88,28 %;
  INT8 QAT + gradientes cuantizados simulados 87,76 %.
- GEMM aislada Conv2 dW, VLEN 256: 471 778 instrucciones FP32 RVV
  frente a 138 535 instrucciones INT8 RVV (70,64 % menos).
- La verificación del producto entero INT8/INT32 coincidió con su
  referencia NumPy en los casos ensayados.

**Límites:** QEMU cuenta instrucciones, no ciclos ni aceleración real.
Los entrenamientos con INT8/FP16 son simulaciones; no demuestran
entrenamiento nativo de precisión reducida en RISC-V. Una futura unidad
MAC INT8 en FPGA no equivale a una implementación RVV estándar.

Para contexto y resultados históricos: `docs/README_TECNICO_ANTERIOR.md`.
