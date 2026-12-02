# Bitácora Tang Nano 9K

**Responsable:** Santiago Chavarria Azofeifa
**Estado:** pruebas de E/S, RV32I, benchmarks escalares y GEMM 4x4 con acelerador MAC4 confirmados físicamente. El MAC4 es personalizado, no RVV. Su reporte indica 2 DSP, 10% de registros y Fmax de 50.913 MHz sin violaciones STA.

| Fecha | Objetivo | Herramientas / versión | Resultado verificable | Pendientes |
|---|---|---|---|---|
| 2026-12-01 | Instalar entorno y detectar placa | Gowin EDA V1.9.12.04 y Gowin Programmer; Windows 11 (versión más reciente a la fecha; número de compilación: **por completar**); licencia obtenida (no se sube al repo) | Programmer detecta la placa y carga el bitstream por USB. Evidencia: **adjuntar captura del Programmer** | Confirmar edición/licencia usada; anotar compilación de Windows (comando `winver`) |
| 2026-12-01 | Prueba 1: contador binario en los 6 LEDs (E/S mínima) | Gowin EDA (síntesis y place & route), Programmer en modo SRAM; fuentes `top.v` y `tangnano9k.cst` | LEDs cuentan en binario, LED 0 con periodo aprox. 0.31 s y LED 5 aprox. 9.9 s. | Adjuntar reporte de recursos de la FPGA; probar carga a flash |
| 2026-12-01 | Prueba 2: botón y UART TX | Gowin EDA, Programmer en modo SRAM, terminal serial (programa: **por completar**); fuentes `top.v` y `tangnano9k.cst` | Botón alterna la velocidad del contador (x4). Terminal a 115200 8N1 recibe un dígito hexadecimal (0 a 7) y salto de línea cada aprox. 1.24 s. Evidencia: **adjuntar captura de la terminal** | Registrar polaridad real del botón (valor de `BTN_ACTIVE` que funcionó); adjuntar reporte de recursos |
| 2026-12-01 | Fase B: prueba de humo RV32I en la placa | PicoRV32, Gowin EDA, Programmer y terminal serial | Usuario confirma que el firmware ejecuta en la Tang Nano 9K y produce la salida/LEDs esperados. | Adjuntar captura; guardar reportes de síntesis, recursos y temporización |
| 2026-12-01 | Fase B.1: conteo físico de ciclos de suma escalar de arreglos | Tang Nano 9K, PicoRV32 `rdcycle`, UART 115200 8N1; tres ejecuciones reportadas por el usuario | Las tres ejecuciones: 32 sumas, `1218` ciclos (`0x000004C2`), checksum `0x00000650`; coincide con Icarus. A 27 MHz, 1218 ciclos equivalen a aprox. 45.1 us. | Guardar captura del terminal y reportes de recursos/timing |
| 2026-12-01 | Fase B.2: GEMM 2x2 escalar RV32I | Tang Nano 9K, PicoRV32 `rdcycle`, UART 115200 8N1; tres ejecuciones reportadas por el usuario | Las tres ejecuciones: `A=[[1,2],[3,4]]`, `B=[[5,6],[7,8]]`, `C=[[19,22],[43,50]]`; checksum `0x00000086`, `1541` ciclos (`0x00000605`), coincide con Icarus. A 27 MHz son aprox. 57.1 us. Multiplicación shift-and-add por software, sin extensión M. | Guardar captura del terminal y reportes Gowin de recursos/timing |
| 2026-12-01 | Fase B.3: GEMM 4x4 escalar RV32I | Tang Nano 9K, firmware `gemm_4x4.S`, PicoRV32 `rdcycle`, UART 115200 8N1; tres ejecuciones reportadas por el usuario | Las tres ejecuciones: checksum `0x00001350`, `11833` ciclos (`0x00002E39`), coincide con Icarus. A 27 MHz son aprox. 438.3 us. El testbench simulado verifica los 16 elementos de `C`. | Guardar captura del terminal y reporte Gowin de recursos |
| 2026-12-01 | Reporte STA de Gowin para GEMM 4x4 escalar | Captura compartida por el usuario | Reloj `clk` restringido a 20 ns (50 MHz); Fmax actual reportada 50.913 MHz. 1864 paths y 1517 endpoints analizados; 0 failing endpoints, 0 setup/hold violations y TNS 0. La restricción es más exigente que el reloj físico de 27 MHz. | Obtener el reporte STA de la versión MAC4 |
| 2026-12-01 | Utilización de recursos sintetizados para GEMM 4x4 escalar | Gowin Synthesis Report; valores compartidos por el usuario | 22% Logic, 9% Register (579/6693 FF), 8% BSRAM (2/26), 9 I/O ports. Desglose: 250 ALU y 16 RAM16SDP4. El reporte presenta cifras que no cuadran entre sí: LUT=1529 en Resource Usage y LUT=1539 en Resource Utilization Summary; además, 1539+250+16 no suma el Logic total reportado de 1885. | Obtener el reporte de recursos de la versión MAC4 |
| 2026-12-01 | Utilización post place-and-route para GEMM 4x4 escalar | Gowin Place & Route Report; valores compartidos por el usuario | Logic 1893/8640 (22%; desglosado como 1537 LUT, 260 ALU y 16 SSRAM), registros 579/6693 (9%; 578 FF lógicos y 1 FF de E/S), BSRAM 1 SDPB + 1 pROM (8%), CLS 1119/4320 (26%), E/S 9/71 (13%). Bancos: 1/25, 1/23 y 7/23. Relojes: PRIMARY 1/8, LW 3/8 y GCLK_PIN 2/3. El total Logic (1893) no coincide con la suma de las categorías listadas (1813); conservar el valor reportado y verificar si el informe define categorías adicionales. | Obtener el reporte de recursos post place-and-route de la versión MAC4 |
| 2026-12-01 | Fase C.1: GEMM 4x4 con acelerador MAC4 en simulación | PicoRV32 RV32I, periférico memory-mapped de producto punto de 4 lanes INT8 con acumulación INT32; Icarus Verilog | El GEMM produce checksum `0x00001350` y los 16 resultados esperados. `rdcycle` mide 3289 ciclos frente a 11833 del GEMM escalar: 3.60x menos ciclos (72.2% de reducción) en simulación. La prueba también verifica productos signed INT8. | Conservar la simulación como referencia |
| 2026-12-01 | Fase C.2: GEMM 4x4 MAC4 en Tang Nano 9K | Tang Nano 9K, PicoRV32 `rdcycle`, UART 115200 8N1; tres ejecuciones reportadas por el usuario | Las tres ejecuciones físicas: `RV32I DOT4`, 3289 ciclos (`0x00000CD9`) y checksum `0x00001350`; coincide con Icarus. A 27 MHz son aprox. 121.8 us, 3.60x menos ciclos (72.2% de reducción) que el GEMM escalar físico de 11833 ciclos. | Guardar captura UART como evidencia |
| 2026-12-01 | Recursos y STA de Gowin para GEMM 4x4 MAC4 | Reporte compartido por el usuario | Recursos: 9 I/O, 629 registros (10%), LUT=1520 en Resource Usage y LUT=1530 en Resource Utilization Summary, 250 ALU, 16 RAM16, 2 DSP `MULTADDALU18X18`, 2 BSRAM (1 SDPB + 1 pROM; 8%). Logic=1876/8640 (22%). STA: reloj `clk` a 20 ns (50 MHz), Fmax 50.913 MHz, 7 niveles lógicos, 1864 paths/1517 endpoints, 0 violaciones setup/hold y TNS 0. La restricción es más exigente que el reloj físico de 27 MHz. El reporte vuelve a presentar cifras que no cuadran: 1520 vs. 1530 LUT y 1530+250+16=1796 frente a Logic=1876. | Guardar captura del reporte |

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

Conservar las capturas del reporte MAC4 junto a los del baseline. El MAC4 es un acelerador personalizado de producto punto, no una implementación de RVV. Después se puede evaluar un GEMM mayor, comprobando que matrices y stack caben en la RAM de 1 KiB.
