/*
 * GEMM INT8 escalar en RISC-V.
 *
 * Entradas: archivos RVVINT81 generados por
 * cuantizar_backprop_int8.py.
 *
 * Operandos: INT8
 * Acumulacion: INT32
 * Resultado reconstruido: FP32
 *
 * Objetivo: validar exactamente el calculo entero
 * antes de implementar instrucciones RVV.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <limits.h>

static int leer(void *destino, size_t tam, size_t n, FILE *f) {
    return fread(destino, tam, n, f) == n;
}

static void gemm_int8(
    const int8_t *a,
    const int8_t *b,
    int32_t *c,
    int m,
    int k,
    int n
) {
    memset(c, 0, (size_t)m * n * sizeof(int32_t));

    for (int i = 0; i < m; i++) {
        for (int p = 0; p < k; p++) {

            int32_t av = (int32_t)a[(size_t)i * k + p];

            for (int j = 0; j < n; j++) {
                c[(size_t)i * n + j] +=
                    av * (int32_t)b[(size_t)p * n + j];
            }
        }
    }
}

int main(int argc, char **argv) {

    if (argc != 2) {
        fprintf(stderr, "Uso: %s archivo_int8.bin\n", argv[0]);
        return 2;
    }

    FILE *f = fopen(argv[1], "rb");

    if (!f) {
        perror(argv[1]);
        return 2;
    }

    char magic[8];
    uint32_t dims[3];
    float sa, sb;

    if (!leer(magic, 1, 8, f) ||
        memcmp(magic, "RVVINT81", 8) != 0 ||
        !leer(dims, sizeof(uint32_t), 3, f) ||
        !leer(&sa, sizeof(float), 1, f) ||
        !leer(&sb, sizeof(float), 1, f)) {

        fprintf(stderr, "Cabecera incorrecta\n");
        fclose(f);
        return 2;
    }

    int m = (int)dims[0];
    int k = (int)dims[1];
    int n = (int)dims[2];

    if (m <= 0 || k <= 0 || n <= 0 ||
        m > 4096 || k > 4096 || n > 4096 ||
        (int64_t)k * 127 * 127 > INT32_MAX ||
        !isfinite(sa) || !isfinite(sb) ||
        sa <= 0 || sb <= 0) {

        fprintf(stderr, "Dimensiones o escalas invalidas\n");
        fclose(f);
        return 2;
    }

    size_t na = (size_t)m * k;
    size_t nb = (size_t)k * n;
    size_t nc = (size_t)m * n;

    int8_t *a = malloc(na);
    int8_t *b = malloc(nb);

    int32_t *referencia_i32 = malloc(nc * sizeof(int32_t));
    float *referencia_f32 = malloc(nc * sizeof(float));
    int32_t *c = malloc(nc * sizeof(int32_t));

    if (!a || !b || !referencia_i32 ||
        !referencia_f32 || !c) {

        fprintf(stderr, "Error de memoria\n");
        fclose(f);
        free(a); free(b);
        free(referencia_i32);
        free(referencia_f32);
        free(c);
        return 2;
    }

    int correcto =
        leer(a, 1, na, f) &&
        leer(b, 1, nb, f) &&
        leer(referencia_i32, sizeof(int32_t), nc, f) &&
        leer(referencia_f32, sizeof(float), nc, f);

    fclose(f);

    if (!correcto) {
        fprintf(stderr, "Archivo incompleto\n");
        free(a); free(b);
        free(referencia_i32);
        free(referencia_f32);
        free(c);
        return 2;
    }

    gemm_int8(a, b, c, m, k, n);

    size_t diferentes = 0;
    double error2 = 0.0;
    double norma2 = 0.0;
    double max_error = 0.0;
    double checksum = 0.0;

    float escala = sa * sb;

    for (size_t p = 0; p < nc; p++) {

        if (c[p] != referencia_i32[p])
            diferentes++;

        float reconstruido = (float)c[p] * escala;

        double ref = (double)referencia_f32[p];
        double err = (double)reconstruido - ref;

        error2 += err * err;
        norma2 += ref * ref;

        if (fabs(err) > max_error)
            max_error = fabs(err);

        checksum += (double)c[p];
    }

    double error_relativo =
        sqrt(error2 / fmax(norma2, 1e-30));

    printf("=== GEMM INT8 RISC-V ESCALAR ===\n");
    printf("GEMM=(%dx%d)@(%dx%d)\n", m, k, k, n);

    printf("MAC=%llu\n",
        (unsigned long long)m *
        (unsigned long long)k *
        (unsigned long long)n);

    printf("Escalas: A=%.9g B=%.9g\n", sa, sb);

    printf("checksum_INT32=%.0f\n", checksum);

    printf("diferencias_INT32=%zu/%zu\n", diferentes, nc);

    printf("error_max_vs_FP32=%.9e\n", max_error);

    printf("error_rel_L2_vs_FP32=%.6f%%\n",
        100.0 * error_relativo);

    free(a);
    free(b);
    free(referencia_i32);
    free(referencia_f32);
    free(c);

    return diferentes == 0 ? 0 : 1;
}
