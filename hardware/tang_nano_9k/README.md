# Investigación física — Tang Nano 9K

**Estado:** prueba de humo RV32I, suma escalar, GEMM escalar 2x2/4x4 y GEMM 4x4 acelerado confirmados físicamente. El MAC4 personalizado (no RVV) dio 3289 ciclos en tres ejecuciones, frente a los 11833 del GEMM escalar. Su reporte Gowin muestra 2 DSP, 10% de registros y Fmax 50.913 MHz sin violaciones STA.

**Plataforma elegida:** Sipeed Tang Nano 9K, FPGA Gowin GW1NR-LV9QN88PC6/I5. No es una placa Xilinx. **Vivado no implementa ni programa directamente este dispositivo.**

## Herramientas para Windows

| Herramienta | Uso | Prioridad |
|---|---|---|
| [Gowin EDA / Programmer](https://www.gowinsemi.com/en/support/download_eda/) | Sintetizar, implementar, reportar recursos y programar la Tang Nano 9K | Necesaria |
| [Guía Sipeed de instalación](https://wiki.sipeed.com/hardware/en/tang/common-doc/install-the-ide.html) | Modelo del dispositivo, selección de edición, licencia, drivers | Necesaria |
| Git + VS Code | Control de versiones y edición de documentación/HDL | Necesaria |
| Icarus Verilog + GTKWave | Simulación de HDL sencillo y trazas, cuando se requieran | Opcional |
| [openFPGALoader](https://github.com/trabucayre/openFPGALoader) | Alternativa de programación, si es compatible con el entorno | Opcional |
| Toolchain GCC RISC-V para firmware | Compilar pruebas RV32I cuando exista un núcleo funcional | Posterior |

**Importante:** la edición específica de Gowin EDA y la licencia deben verificarse en las guías oficiales de la tarjeta y la versión descargada; no asumir que cualquier edición funciona.

## Referencias para estudiar antes de implementar

- [Tang Nano 9K — documentación oficial](https://wiki.sipeed.com/hardware/en/tang/Tang-Nano-9K/Nano-9K.html)
- [Instalar IDE y programador — Sipeed](https://wiki.sipeed.com/hardware/en/tang/common-doc/install-the-ide.html)
- [PicoRV32](https://github.com/YosysHQ/picorv32): núcleo RISC-V pequeño, configurable; **no es RVV**.
- [Documentación de extensión vectorial RISC-V](https://docs.riscv.org/reference/isa/unpriv/v-st-ext.html): comparación conceptual, no implica soporte en Tang.
- Proyecto anterior del taller: revisarlo como antecedente, sin copiar automáticamente su diseño a este repositorio.

## Ruta de investigación (sin comprometer una arquitectura)

**A — Entorno:** identificar la placa y el dispositivo, instalar Gowin, verificar programador, crear una prueba mínima de E/S y registrar evidencia.

**B — RV32I:** prueba de humo, suma escalar de 32 elementos (1218 ciclos), GEMM 2x2 (1541 ciclos) y GEMM 4x4 escalar (11833 ciclos) medidos físicamente, cada benchmark repetido tres veces. Ya se guardaron reportes de temporización y recursos en la bitácora.

**C — Aceleración:** se implementó en el SoC un MAC4 memory-mapped que calcula el producto punto de cuatro pares signed INT8 y acumula en INT32. El GEMM 4x4 acelerado dio 3289 ciclos en simulación y en tres ejecuciones físicas, frente a 11833 del baseline escalar; la medición incluye packing y transacciones MMIO. El reporte Gowin indica 2 DSP, Logic 22%, registros 10% y Fmax 50.913 MHz sin violaciones setup/hold. El reporte presenta discrepancias internas en las cifras de LUT/Logic, anotadas en `BITACORA.md`. Este periférico es personalizado y no es una implementación de RVV.

**D — Validación:** entregar resultados, archivos fuente pertinentes, reporte de uso de FPGA y metodología reproducible.

## Cómo empezar en Windows

```powershell
git clone <URL-PRIVADA-DEL-REPOSITORIO>
cd ADC1-RVV-Precision-Lab
git switch -c research/tang-nano-9k
```

No ejecutar `git clone` hasta tener acceso como colaborador al repositorio privado. Registrar investigación en `BITACORA.md`, empezando por la instalación y prueba mínima; no añadir carpetas temporales del IDE ni archivos de licencia.
