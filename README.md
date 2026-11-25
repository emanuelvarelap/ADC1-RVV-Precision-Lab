# ADC1: Experimento de precisión y RVV sin hardware adicional

## Objetivo

Investigar la influencia de la precisión numérica sobre almacenamiento y
exactitud de una clasificación de imágenes; comprobar por separado que
instrucciones RVV pueden ejecutar GEMM en QEMU con diferentes VLEN.

**No es aún una comparación de velocidad arquitectónica rigurosa.**

## Preparación en CachyOS / Arch

```bash
sudo pacman -S --needed python python-pip qemu-user riscv64-linux-gnu-gcc riscv64-linux-gnu-glibc riscv64-linux-gnu-binutils
python -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install numpy scikit-learn
```

Si la creación del venv o instalación de paquetes está condicionada por la
configuración del sistema, se puede usar un venv sin `--system-site-packages`.

## Experimento A: exactitud vs almacenamiento

```bash
python precision_digits.py
```

Genera `resultados_precision.csv` con exactitud sobre el conjunto Digits de
scikit-learn (dígitos manuscritos 8x8), acuerdo con FP32 y memoria nominal
ocupada por los pesos. La red es una MLP pequeña para comenzar de forma
reproducible con una clasificación real, no una CNN. En una siguiente etapa
se puede sustituir por una CNN con un framework especializado.

**Control:** mantiene idéntico conjunto de datos, entrenamiento y pesos para
las tres inferencias. FP16 redondea pesos/activaciones, INT8 aplica
cuantización simétrica por tensor, acumulación INT32 y posterior desescalado.
Los tamaños INT8 no contabilizan escalas/offset ni los acumuladores.

**NO usar su tiempo CPU como velocidad RISC-V**: la implementación de
NumPy, el hardware anfitrión y las conversiones condicionan el tiempo.

## Experimento B: RISC-V escalar vs RVV funcional

```bash
bash run_qemu.sh
```

Se compila la misma multiplicación matricial 64x64 en dos versiones RISC-V:
- Escalar: arquitectura rv64gc, autovectorización deshabilitada.
- Vectorial: rv64gcv, instrucciones RVV explícitas (intrinsics).

Se comprueba el resultado frente a implementación escalar y se repite
RVV con `VLEN=128`, `256` y `512`. `objdump` permite verificar que existen
instrucciones vectoriales en el binario.

**ATENCIÓN:** no reportar tiempo de QEMU como speedup del procesador RISC-V,
ni número de elementos por registro como operaciones por ciclo. QEMU es
principalmente un emulador funcional; usar simulador microarquitectónico
bien configurado o hardware RISC-V para obtener ciclos representativos.

## Registros para el paper

Documentar versión de Python, NumPy, scikit-learn, QEMU y GCC; semilla;
conjunto de datos; arquitectura del modelo; formatos de cuantización;
porcentaje de acierto; comparación con FP32; tamaño de pesos; VLEN;
ensamblador y comprobación de igualdad de resultados.

## Próximos experimentos

1. Sustituir la MLP por una CNN pequeña y cuantizar pesos + activaciones.
2. Compilar kernels RISC-V FP32, FP16 (si `Zvfh` está soportado) e INT8;
   validar intrinsics vectoriales y conteos de instrucción.
3. Medir ciclos y memoria en gem5 bajo configuraciones fijas; documentar
   limitaciones del modelo antes de hacer afirmaciones de rendimiento.
4. Comparar el error de clasificación y la aceleración por capa además de
   cualquier métrica global.
