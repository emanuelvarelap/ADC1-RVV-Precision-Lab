
/*
 * GEMM INT8 + acumulacion INT32 con RISC-V RVV.
 *
 * Usa archivos RVVINT81 de cuantizar_backprop_int8.py.
 * Mantiene acumuladores en registros vectoriales.
 *
 * Validacion contra NumPy INT32 y referencia FP32.
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <riscv_vector.h>

static int leer(void *dst, size_t size, size_t n, FILE *f) {
    return fread(dst, size, n, f) == n;
}

static void gemm_int8_rvv(
    const int8_t *a,
    const int8_t *b,
    int32_t *c,
    int m, int k, int n
) {
    for (int i = 0; i < m; ++i) {

        for (int j = 0; j < n;) {

            size_t vl = __riscv_vsetvl_e8m1((size_t)(n - j));

            /* Acumulador INT32: LMUL=4. */
            vint32m4_t acc = __riscv_vmv_v_x_i32m4(0, vl);

            for (int p = 0; p < k; ++p) {

                int16_t av = (int16_t)a[(size_t)i * k + p];

                /* Cargar operandos B como INT8. */
                vint8m1_t vb8 = __riscv_vle8_v_i8m1(
                    b + (size_t)p * n + j, vl
                );

                /* Extension con signo INT8 -> INT16. */
                vint16m2_t vb16 = __riscv_vsext_vf2_i16m2(
                    vb8, vl
                );

                /* INT16 x INT16, acumulacion INT32. */
                acc = __riscv_vwmacc_vx_i32m4(
                    acc, av, vb16, vl
                );
            }

            /* Escribir una vez el resultado acumulado. */
            __riscv_vse32_v_i32m4(
                c + (size_t)i * n + j, acc, vl
            );

            j += (int)vl;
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
    int32_t *ref32 = malloc(nc * sizeof(int32_t));
    float *ref_fp32 = malloc(nc * sizeof(float));
    int32_t *c = malloc(nc * sizeof(int32_t));

    if (!a || !b || !ref32 || !ref_fp32 || !c) {
        fprintf(stderr, "Error de memoria\n");
        fclose(f);
        free(a); free(b); free(ref32);
        free(ref_fp32); free(c);
        return 2;
    }

    int ok =
        leer(a, 1, na, f) &&
        leer(b, 1, nb, f) &&
        leer(ref32, sizeof(int32_t), nc, f) &&
        leer(ref_fp32, sizeof(float), nc, f);

    fclose(f);

    if (!ok) {
        fprintf(stderr, "Archivo incompleto\n");
        free(a); free(b); free(ref32);
        free(ref_fp32); free(c);
        return 2;
    }

    gemm_int8_rvv(a, b, c, m, k, n);

    size_t diferentes = 0;
    double error2 = 0.0;
    double norma2 = 0.0;
    double max_error = 0.0;
    double checksum = 0.0;

    float escala = sa * sb;

    for (size_t i = 0; i < nc; ++i) {

        if (c[i] != ref32[i])
            diferentes++;

        float reconstruido = (float)c[i] * escala;
        double ref = (double)ref_fp32[i];
        double error = (double)reconstruido - ref;

        error2 += error * error;
        norma2 += ref * ref;

        if (fabs(error) > max_error)
            max_error = fabs(error);

        checksum += (double)c[i];
    }

    printf("=== GEMM INT8 RISC-V RVV ===\n");
    printf("GEMM=(%dx%d)@(%dx%d)\n", m, k, k, n);
    printf("MAC=%llu\n",
        (unsigned long long)m * k * n);

    printf("checksum_INT32=%.0f\n", checksum);
    printf("diferencias_INT32=%zu/%zu\n", diferentes, nc);
    printf("error_max_vs_FP32=%.9e\n", max_error);

    printf("error_rel_L2_vs_FP32=%.6f%%\n",
        100.0 * sqrt(error2 / fmax(norma2, 1e-30)));

    free(a);
    free(b);
    free(ref32);
    free(ref_fp32);
    free(c);

    return diferentes == 0 ? 0 : 1;
}
