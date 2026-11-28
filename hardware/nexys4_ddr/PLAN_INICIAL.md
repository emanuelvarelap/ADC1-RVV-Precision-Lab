
# Plan inicial — Nexys 4 DDR

Herramienta: AMD/Xilinx Vivado.

Objetivo:
Implementar y validar una operación INT8/INT32
con los mismos vectores utilizados en Tang Nano 9K.

Etapas:
1. Crear testbench y comprobar las referencias.
2. Implementar el mismo motor MAC secuencial.
3. Evaluar variantes paralelas si procede.
4. Sintetizar para el FPGA de la Nexys 4 DDR.
5. Registrar recursos, frecuencia y ciclos.

Si posteriormente se integra el motor a un
procesador RV32I existente, documentar la interfaz,
los registros y el protocolo de control.

La integración con RV32I es opcional y no demuestra,
por sí misma, compatibilidad con RVV.

Las comparaciones entre placas deben indicar
las diferencias de dispositivos y herramientas.
