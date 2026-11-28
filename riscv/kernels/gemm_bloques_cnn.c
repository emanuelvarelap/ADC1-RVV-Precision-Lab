/*
 * GEMM FP32 de bloques representativos de Conv2 y Conv3 de Fashion-MNIST.
 * No hace entrenamiento de IA: las dimensiones se derivan de las capas,
 * pero los datos se generan de forma determinista para verificar kernels.
 *
 * Conv2: GEMM de referencia (100352 x 288) @ (288 x 64), batch 128.
 * Conv3: GEMM de referencia ( 25088 x 576) @ (576 x 64), batch 128.
 * Aqui solo probamos M=32 filas, con K y N completos.
 *
 * Uso: ./programa conv2 scalar
 *      ./programa conv2 basic
 *      ./programa conv2 optimized
 * Las variantes basic y optimized exigen compilacion con -DUSE_RVV.
 * QEMU sirve para verificaciones funcionales, NO para estimar speedup real.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef USE_RVV
#include <riscv_vector.h>
#endif

static void fill_inputs(float *a, float *b, size_t n_a, size_t n_b) {
    for (size_t p = 0; p < n_a; ++p)
        a[p] = (float)((int)((p * 17u) % 53u) - 26) / 100.0f;
    for (size_t p = 0; p < n_b; ++p)
        b[p] = (float)((int)((p * 11u) % 47u) - 23) / 100.0f;
}

static void scalar_gemm(const float *a, const float *b, float *c,
                        int m, int kmax, int n) {
    memset(c, 0, (size_t)m * n * sizeof(*c));
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < kmax; ++k) {
            float av = a[(size_t)i * kmax + k];
            for (int j = 0; j < n; ++j)
                c[(size_t)i * n + j] += av * b[(size_t)k * n + j];
        }
}

#ifdef USE_RVV
static void rvv_basic(const float *a, const float *b, float *c,
                      int m, int kmax, int n) {
    memset(c, 0, (size_t)m * n * sizeof(*c));
    for (int i = 0; i < m; ++i)
        for (int k = 0; k < kmax; ++k) {
            float av = a[(size_t)i * kmax + k];
            for (int j = 0; j < n;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
                vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + (size_t)k*n + j, vl);
                vfloat32m1_t vc = __riscv_vle32_v_f32m1(c + (size_t)i*n + j, vl);
                vc = __riscv_vfmacc_vf_f32m1(vc, av, vb, vl);
                __riscv_vse32_v_f32m1(c + (size_t)i*n + j, vc, vl);
                j += (int)vl;
            }
        }
}

static void rvv_optimized(const float *a, const float *b, float *c,
                          int m, int kmax, int n) {
    memset(c, 0, (size_t)m * n * sizeof(*c));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            /* Una carga inicial del acumulador, no una por cada k. */
            vfloat32m1_t vc = __riscv_vle32_v_f32m1(c + (size_t)i*n + j, vl);
            for (int k = 0; k < kmax; ++k) {
                float av = a[(size_t)i * kmax + k];
                vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + (size_t)k*n + j, vl);
                vc = __riscv_vfmacc_vf_f32m1(vc, av, vb, vl);
            }
            __riscv_vse32_v_f32m1(c + (size_t)i*n + j, vc, vl);
            j += (int)vl;
        }
}
#endif

int main(int argc, char **argv) {
    if (argc != 3 || (strcmp(argv[1], "conv2") && strcmp(argv[1], "conv3"))) {
        fprintf(stderr, "Uso: %s conv2|conv3 scalar|basic|optimized\n", argv[0]);
        return 2;
    }
    const char *layer = argv[1];
    const char *mode = argv[2];
    const int m = 32;
    const int kmax = strcmp(layer, "conv2") == 0 ? 288 : 576;
    const int n = 64;
    size_t na = (size_t)m * kmax, nb = (size_t)kmax * n, nc = (size_t)m * n;
    float *a = malloc(na * sizeof(float)), *b = malloc(nb * sizeof(float));
    float *c = malloc(nc * sizeof(float)), *reference = malloc(nc * sizeof(float));
    if (!a || !b || !c || !reference) {
        fprintf(stderr, "Error al reservar memoria\n");
        free(a); free(b); free(c); free(reference);
        return 2;
    }
    fill_inputs(a, b, na, nb);
    scalar_gemm(a, b, reference, m, kmax, n);

    if (strcmp(mode, "scalar") == 0) {
        scalar_gemm(a, b, c, m, kmax, n);
#ifdef USE_RVV
    } else if (strcmp(mode, "basic") == 0) {
        rvv_basic(a, b, c, m, kmax, n);
    } else if (strcmp(mode, "optimized") == 0) {
        rvv_optimized(a, b, c, m, kmax, n);
#endif
    } else {
        fprintf(stderr, "Modo no disponible en este ejecutable: %s\n", mode);
        free(a); free(b); free(c); free(reference);
        return 2;
    }

    double maxabs = 0.0, ssq = 0.0, checksum = 0.0;
    int exact_different = 0, out_of_tolerance = 0, nonfinite = 0;
    for (size_t p = 0; p < nc; ++p) {
        double v = (double)c[p], ref = (double)reference[p];
        if (!isfinite(v) || !isfinite(ref)) { nonfinite++; continue; }
        double d = fabs(v - ref);
        if (d > maxabs) maxabs = d;
        ssq += d*d;
        checksum += v;
        if (c[p] != reference[p]) exact_different++;
        if (d > 0.0001 + 0.0001*fabs(ref)) out_of_tolerance++;
    }

    printf("capa=%s modo=%s GEMM=(%dx%d)@(%dx%d) MAC=%llu\n",
           layer, mode, m, kmax, kmax, n,
           (unsigned long long)m*(unsigned long long)kmax*(unsigned long long)n);
    printf("checksum=%.15f error_max=%.15e rmse=%.15e\n",
           checksum, maxabs, sqrt(ssq / (double)nc));
    printf("diferencias_exactas=%d/%zu fuera_tolerancia=%d no_finitos=%d\n",
           exact_different, nc, out_of_tolerance, nonfinite);
    free(a); free(b); free(c); free(reference);
    return (out_of_tolerance || nonfinite) ? 1 : 0;
}
