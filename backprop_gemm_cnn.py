from pathlib import Path
import csv
import numpy as np

SALIDA = Path('resultados_backprop')
SALIDA.mkdir(exist_ok=True)
CONFIG = [('conv2', 32, 288, 64, 42), ('conv3', 32, 576, 64, 43)]
FILAS = []


def gradiente_numerico(matriz, i, j, funcion, eps=1e-5):
    original = matriz[i, j]
    matriz[i, j] = original + eps
    mayor = funcion()
    matriz[i, j] = original - eps
    menor = funcion()
    matriz[i, j] = original
    return (mayor - menor) / (2 * eps)


for capa, m, k, n, semilla in CONFIG:
    rng = np.random.default_rng(semilla)
    x = (rng.standard_normal((m, k)) * 0.05).astype(np.float32)
    w = (rng.standard_normal((k, n)) * 0.05).astype(np.float32)
    dy = (rng.standard_normal((m, n)) * 0.05).astype(np.float32)

    # Forward: Y = X @ W; retropropagacion: dW = X.T @ dY; dX = dY @ W.T.
    y = x @ w
    dw = x.T @ dy
    dx = dy @ w.T

    # Comprobar las formulas de gradiente en doble precision mediante diferencias finitas.
    x64, w64, dy64 = x.astype(np.float64), w.astype(np.float64), dy.astype(np.float64)
    dw64 = x64.T @ dy64
    dx64 = dy64 @ w64.T
    funcion = lambda: float(np.sum((x64 @ w64) * dy64))
    errores = []
    for i, j in [(0, 0), (k - 1, n - 1)]:
        num = gradiente_numerico(w64, i, j, funcion)
        errores.append(abs(num - dw64[i, j]))
        assert np.isclose(num, dw64[i, j], atol=1e-7, rtol=1e-5)
    for i, j in [(0, 0), (m - 1, k - 1)]:
        num = gradiente_numerico(x64, i, j, funcion)
        errores.append(abs(num - dx64[i, j]))
        assert np.isclose(num, dx64[i, j], atol=1e-7, rtol=1e-5)

    np.savez_compressed(SALIDA / f'{capa}_referencia_fp32.npz',
                        x=x, w=w, dy=dy, y=y, dw=dw, dx=dx)

    for operacion, a, b, c in [
        ('forward', x, w, y),
        ('grad_pesos_dW', x.T, dy, dw),
        ('grad_activaciones_dX', dy, w.T, dx),
    ]:
        FILAS.append({
            'capa': capa, 'operacion': operacion,
            'M': a.shape[0], 'K': a.shape[1], 'N': b.shape[1],
            'MAC': a.shape[0] * a.shape[1] * b.shape[1],
            'checksum': f'{np.sum(c, dtype=np.float64):.12f}',
            'norma_l2': f'{np.linalg.norm(c):.12f}',
        })
    print(f'{capa}: dW={dw.shape}, dX={dx.shape}, '
          f'max_error_gradiente_numerico={max(errores):.3e} [OK]')

with (SALIDA / 'resumen_gemm_backprop.csv').open('w', newline='', encoding='utf-8') as archivo:
    writer = csv.DictWriter(archivo, fieldnames=FILAS[0].keys())
    writer.writeheader()
    writer.writerows(FILAS)

print('\nBloques de GEMM para medir en RISC-V:')
for fila in FILAS:
    print(f"{fila['capa']:5s} {fila['operacion']:21s} "
          f"({fila['M']}x{fila['K']}) @ ({fila['K']}x{fila['N']}) "
          f"MAC={fila['MAC']:,}")
print(f'\nReferencias guardadas en {SALIDA}/')
