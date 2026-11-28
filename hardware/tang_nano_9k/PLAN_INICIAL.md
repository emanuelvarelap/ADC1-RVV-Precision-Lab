
# Plan inicial — Tang Nano 9K

Herramienta: Gowin EDA.

Objetivo:
Implementar un motor INT8 con acumulación INT32.

Etapas:
1. Crear testbench con A.mem, B.mem y C_expected.mem.
2. Implementar un MAC secuencial de referencia.
3. Verificar cero diferencias.
4. Estudiar variantes con 2 o 4 MAC paralelos,
   según recursos disponibles.
5. Sintetizar y medir recursos, frecuencia y ciclos.

Registrar:
- LUT y registros.
- Bloques de memoria y DSP.
- Frecuencia máxima reportada.
- Ciclos medidos por operación.
- Resultado de verificación.

No se requiere implementar un procesador RISC-V
completo para la validación inicial del acelerador.

Consultar también el README y la BITACORA existentes.
