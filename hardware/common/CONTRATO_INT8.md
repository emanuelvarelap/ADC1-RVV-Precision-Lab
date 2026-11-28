
# Contrato de operaciones INT8 para FPGA

## Objetivo

Validar un motor de multiplicación matricial con
operandos INT8 y acumulación INT32.

Las implementaciones Tang Nano 9K y Nexys 4 DDR
deben utilizar los mismos vectores de prueba.

## Operación

C = A @ B

A: matriz M x K, enteros con signo de 8 bits.
B: matriz K x N, enteros con signo de 8 bits.
C: matriz M x N, enteros con signo de 32 bits.

C[i,j] = suma(A[i,p] * B[p,j]), p=0,...,K-1.

## Formato de archivos

A.mem:
- Un elemento INT8 por línea.
- Hexadecimal de dos dígitos.
- Complemento a dos.

B.mem:
- Mismo formato.
- Orden row-major.

C_expected.mem:
- Un resultado INT32 por línea.
- Hexadecimal de ocho dígitos.
- Complemento a dos.

metadata.json:
- Dimensiones M, K, N.
- Escalas de cuantización.
- Procedencia de los operandos.

## Reglas de validación

1. Leer A y B de los archivos .mem.
2. Calcular el producto matricial.
3. Comparar cada elemento de C con C_expected.
4. La prueba pasa solamente con cero diferencias.
5. Registrar ciclos, frecuencia y recursos de FPGA
   cuando exista una implementación física.

## Cuantización

Se utiliza cuantización simétrica por tensor:

q = clip(round(x/s), -127, 127)

El producto entero se acumula en INT32.

La reconstrucción numérica aproximada es:

C_aprox = escala_A * escala_B * C_INT32.

Para comprobar el hardware, primero se compara
C_INT32 exactamente. La reconstrucción FP32 es
un análisis numérico adicional.

## Alcance

Las matrices pequeñas sirven para verificar RTL.

La submatriz CNN procede de operandos cuantizados
de Conv3 dW, pero NO representa el gradiente completo.

Un acelerador MAC personalizado NO es una
implementación de la extensión estándar RISC-V RVV.

No se consideran medidas de velocidad los conteos
de instrucciones obtenidos mediante QEMU.
