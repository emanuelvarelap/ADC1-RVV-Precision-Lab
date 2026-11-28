from pathlib import Path
import subprocess
import shutil

base = Path.cwd()

def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()

if git("branch", "--show-current") != "chore/ordenar-repositorio":
    raise SystemExit("ERROR: ejecuta en chore/ordenar-repositorio")
if not (base / "README.md").is_file():
    raise SystemExit("ERROR: ubicate en la raiz del repositorio")

r = Path("resultados")
tracked = set(git("ls-files").splitlines())
translations = {}
for folder in sorted(base.iterdir()):
    if not folder.is_dir():
        continue
    name = folder.name
    if name.startswith("resultados_"):
        dest = r / name.removeprefix("resultados_")
        translations[name] = dest.as_posix()
    elif name.startswith("analisis_"):
        dest = r / "analisis" / name.removeprefix("analisis_")
        translations[name] = dest.as_posix()
    elif name == "evidencias":
        translations[name] = (r / "evidencias").as_posix()

translations["resultados_precision.csv"] = "resultados/precision/digits.csv"
translations["resultados_gradientes_cuantizados"] = "resultados/gradientes_cuantizados"
translations["resultados_rvv_optimizado.txt"] = "resultados/riscv_legacy/resultados_rvv_optimizado.txt"

# Archivamos el README detallado en lugar de eliminarlo.
(base / "docs").mkdir(exist_ok=True)
archivo_historico = base / "docs/README_TECNICO_ANTERIOR.md"
if archivo_historico.exists():
    raise SystemExit("ERROR: el README historico ya existe; evita ejecutar dos veces")
shutil.copy2(base / "README.md", archivo_historico)

# Mover carpetas completas conserva tambien las matrices locales ignoradas.
for antiguo, nuevo in translations.items():
    origen, destino = base / antiguo, base / nuevo
    if not origen.is_dir():
        continue
    if destino.exists():
        raise SystemExit(f"Destino ya existente: {destino}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(origen), str(destino))
    print("[CARPETA]", antiguo, "->", nuevo)

# Mover programas versionados con Git, sin cambiar sus contenidos aun.
movidos = {}
for name in sorted(tracked):
    src = Path(name)
    if len(src.parts) != 1:
        continue
    if src.suffix == ".py":
        dst = Path("experimentos") / src.name
    elif src.name.startswith("contador_qemu") and src.suffix == ".c":
        dst = Path("riscv/qemu") / src.name
    elif src.suffix == ".c":
        dst = Path("riscv/kernels") / src.name
    elif src.suffix == ".sh":
        dst = Path("riscv/pruebas") / src.name
    elif src.suffix == ".txt":
        dst = Path("resultados/riscv_legacy") / src.name
    elif src.suffix == ".md" and src.name != "README.md":
        dst = Path("docs") / src.name
    elif src.name == "resultados_precision.csv":
        dst = Path("resultados/precision/digits.csv")
    else:
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "mv", "--", name, str(dst)], check=True)
    movidos[name] = str(dst)
    print("[CODIGO]", name, "->", dst)

# Mover archivos locales no versionados sin eliminarlos.
(base / "resultados/logs").mkdir(parents=True, exist_ok=True)
for p in sorted(base.iterdir()):
    if not p.is_file() or p.name in tracked:
        continue
    if p.suffix == ".log" or (p.name.startswith("resultados_") and p.suffix == ".txt"):
        shutil.move(str(p), str(base / "resultados/logs" / p.name))
    elif p.name == "resultados_rvv_optimizado.txt":
        dest = base / "resultados/riscv_legacy" / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(p), str(dest))

# Las rutas relativas de los experimentos siguen tomando como base la raiz.
for script in (base / "experimentos").glob("*.py"):
    s = script.read_text(encoding="utf-8")
    s = s.replace("Path(__file__).resolve().parent", "Path(__file__).resolve().parents[1]")
    for old, new in sorted(translations.items(), key=lambda x: -len(x[0])):
        s = s.replace(old, new)
    s = s.replace("python backprop_gemm_cnn.py", "python experimentos/backprop_gemm_cnn.py")
    script.write_text(s, encoding="utf-8")

# Pruebas Bash: las ejecutamos desde cualquier directorio y compilamos las nuevas rutas.
for script in (base / "riscv/pruebas").glob("*.sh"):
    s = script.read_text(encoding="utf-8")
    s = s.replace('cd "$(dirname "$0")"', 'cd "$(dirname "$0")/../.."')
    for source in ["gemm_backprop_riscv.c", "gemm_bloques_cnn.c", "matmul_riscv_optimized.c", "matmul_riscv.c"]:
        s = s.replace(source, "riscv/kernels/" + source)
    for old, new in sorted(translations.items(), key=lambda x: -len(x[0])):
        s = s.replace(old, new)
    script.write_text(s, encoding="utf-8")

# Actualizar referencias internas de CSV, JSON y reportes movidos.
# Por ejemplo, los indices de GEMM contienen rutas a archivos .bin.
for documento in (base / "resultados").rglob("*"):
    if not documento.is_file() or documento.suffix not in (".csv", ".json", ".md"):
        continue
    if documento.stat().st_size > 2_000_000:
        continue
    s = documento.read_text(encoding="utf-8")
    corregido = s
    for old, new in sorted(translations.items(), key=lambda x: -len(x[0])):
        corregido = corregido.replace(old, new)
    if s != corregido:
        documento.write_text(corregido, encoding="utf-8")

# El generador de guias comprueba la nueva ubicacion del kernel.
guias = base / "scripts/preparar_guias_rvv_tang9k.py"
if guias.is_file():
    s = guias.read_text(encoding="utf-8")
    s = s.replace("gemm_bloques_cnn.c", "riscv/kernels/gemm_bloques_cnn.c")
    guias.write_text(s, encoding="utf-8")

ignore = base / ".gitignore"
with ignore.open("a", encoding="utf-8") as f:
    f.write("\n# Datos regenerables de la estructura organizada\n")
    f.write("/resultados/backprop/**/*.bin\n")
    f.write("/resultados/backprop/**/*.npz\n")
    f.write("/resultados/logs/\n")

(base / "README.md").write_text("""# ADC1 — RISC-V vectorial, precisión y aprendizaje de IA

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
""", encoding="utf-8")

# Versionar solamente los archivos que ya estaban versionados antes de migrar.
subprocess.run(["git", "add", "-u"], check=True)
para_agregar = ["README.md", "docs/README_TECNICO_ANTERIOR.md"]
for original in tracked:
    parts = Path(original).parts
    if parts and parts[0] in translations and len(parts) > 1:
        para_agregar.append(str(Path(translations[parts[0]]) / Path(*parts[1:])))
subprocess.run(["git", "add", "-f", "--", *para_agregar], check=True)

print("\n[OK] Archivos reorganizados, rutas ajustadas y cambios preparados en Git.")
print("Verifica: python -m compileall -q experimentos && bash -n riscv/pruebas/*.sh")
