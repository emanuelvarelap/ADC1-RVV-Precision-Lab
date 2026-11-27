# Investigación física — Tang Nano 9K

**Estado:** preparación técnica e investigación; no hay un procesador ni un acelerador de este proyecto implementado y validado todavía.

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

**B — Alternativas de RV32I:** estudiar el procesador del taller y opciones abiertas como PicoRV32; documentar recursos, ROM/RAM, UART, forma de cargar programas y medición de ciclos.

**C — Viabilidad:** proponer un experimento de matrices pequeñas que pueda medirse físicamente; comparar soluciones escalares y aceleradas únicamente si el hardware es verificable.

**D — Validación:** entregar resultados, archivos fuente pertinentes, reporte de uso de FPGA y metodología reproducible.

## Cómo empezar en Windows

```powershell
git clone <URL-PRIVADA-DEL-REPOSITORIO>
cd ADC1-RVV-Precision-Lab
git switch -c research/tang-nano-9k
```

No ejecutar `git clone` hasta tener acceso como colaborador al repositorio privado. Registrar investigación en `BITACORA.md`, empezando por la instalación y prueba mínima; no añadir carpetas temporales del IDE ni archivos de licencia.
