# Bitácora Tang Nano 9K

**Responsable:** Santiago Chavarria Azofeifa
**Estado:** dos pruebas físicas básicas realizadas y funcionando (2026-12-01). Aún no hay un procesador ni un acelerador de este proyecto implementado y validado.

| Fecha | Objetivo | Herramientas / versión | Resultado verificable | Pendientes |
|---|---|---|---|---|
| 2026-12-01 | Instalar entorno y detectar placa | Gowin EDA V1.9.12.04 y Gowin Programmer; Windows 11 (versión más reciente a la fecha; número de compilación: **por completar**); licencia obtenida (no se sube al repo) | Programmer detecta la placa y carga el bitstream por USB. Evidencia: **adjuntar captura del Programmer** | Confirmar edición/licencia usada; anotar compilación de Windows (comando `winver`) |
| 2026-12-01 | Prueba 1: contador binario en los 6 LEDs (E/S mínima) | Gowin EDA (síntesis y place & route), Programmer en modo SRAM; fuentes `top.v` y `tangnano9k.cst` | LEDs cuentan en binario, LED 0 con periodo aprox. 0.31 s y LED 5 aprox. 9.9 s. | Adjuntar reporte de recursos de la FPGA; probar carga a flash |
| 2026-12-01 | Prueba 2: botón y UART TX | Gowin EDA, Programmer en modo SRAM, terminal serial (programa: **por completar**); fuentes `top.v` y `tangnano9k.cst` | Botón alterna la velocidad del contador (x4). Terminal a 115200 8N1 recibe un dígito hexadecimal (0 a 7) y salto de línea cada aprox. 1.24 s. Evidencia: **adjuntar captura de la terminal** | Registrar polaridad real del botón (valor de `BTN_ACTIVE` que funcionó); adjuntar reporte de recursos |

## Detalle técnico de las pruebas

**Placa:** Sipeed Tang Nano 9K, con pantalla LCD y salida HDMI disponibles (no se usan en estas pruebas).

**Dispositivo:** Gowin GW1NR-LV9QN88PC6/I5. Confirmar contra la serigrafía del chip y registrar aquí la selección exacta usada en Gowin (serie, paquete, velocidad, versión): **por completar**.

**Asignación de pines usada**

| Señal | Pin | Notas |
|---|---|---|
| `clk` | 52 | Cristal de 27 MHz |
| `leds[0..5]` | 10, 11, 13, 14, 15, 16 | Activos en bajo |
| `btn1` | 3 | Polaridad: **por confirmar** (parámetro `BTN_ACTIVE`) |
| `uart_tx` | 17 | LVCMOS33, 115200 8N1 |

**Temporización**

- Periodo del bit $k$ del contador: $T_k = 2^{k+1} / (27\times10^{6})$ s. Para $k=22$ es aprox. 0.31 s y para $k=27$ aprox. 9.9 s.
- UART: $\text{CLKS\_PER\_BIT} = \text{round}(27\times10^{6}/115200) = 234$, con baud real $27\times10^{6}/234 \approx 115\,385$ (error aprox. 0.16 %).

**Archivos fuente de las pruebas:** `top.v`, `tangnano9k.cst` (guardar en el repo en la carpeta que corresponda; no subir carpetas temporales del IDE ni archivos de licencia).

## Inventario por verificar

- [x] Placa y dispositivo seleccionados en Gowin (falta registrar la selección exacta).
- [x] Windows 11 y Gowin EDA V1.9.12.04 (la licencia no se sube).
- [ ] Versión del Programmer (confirmar que corresponde a la misma instalación) y drivers.
- [ ] Núcleo del taller anterior y dependencias Xilinx/Vivado que impedirían portarlo directamente.
- [ ] Recursos disponibles y estrategia reproducible para medir ciclos de una carga conocida.
- [ ] Probar carga a flash (hasta ahora solo SRAM).

## Siguiente paso propuesto

Fase B del README: probar un núcleo RV32I pequeño (por ejemplo PicoRV32) con ROM/RAM mínima y reutilizando el UART validado en la Prueba 2, para imprimir desde un programa y definir cómo medir ciclos.
