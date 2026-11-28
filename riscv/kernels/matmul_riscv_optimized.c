/*
 * GEMM FP32: versión escalar y versión con instrucciones intrínsecas RVV.
 * Objetivo: comprobar funcionalidad vectorial y variar VLEN en QEMU.
 * NO usar los tiempos de QEMU para afirmar speedup en hardware real.
 *
 * Compilar escalar: riscv64-linux-gnu-gcc -O2 -static -march=rv64gc -mabi=lp64d matmul_riscv.c -o matmul_scalar
 * Compilar RVV:     riscv64-linux-gnu-gcc -O2 -static -march=rv64gcv -mabi=lp64d -DUSE_RVV matmul_riscv.c -o matmul_rvv
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#ifdef USE_RVV
#include <riscv_vector.h>
#endif
#define N 64

static float A[N*N], B[N*N], C[N*N], REF[N*N];

static void init_data(void) {
    for (int i=0; i<N*N; ++i) {
        A[i] = (float)((i*13)%31-15) / 50.0f;
        B[i] = (float)((i*7)%29-14) / 40.0f;
    }
}

static void scalar_gemm(float *out) {
    memset(out, 0, sizeof(float)*N*N);
    for (int i=0; i<N; ++i)
      for (int k=0; k<N; ++k) {
        float a = A[i*N+k];
        for (int j=0; j<N; ++j) out[i*N+j] += a*B[k*N+j];
      }
}

#ifdef USE_RVV
static void kernel(float *out) {
    memset(out, 0, sizeof(float)*N*N);
    for (int i=0; i<N; ++i)
      for (int k=0; k<N; ++k) {
        float a = A[i*N+k];
        for (int j=0; j<N; ) {
          size_t vl = __riscv_vsetvl_e32m1((size_t)(N-j));
          vfloat32m1_t vb = __riscv_vle32_v_f32m1(B+k*N+j, vl);
          vfloat32m1_t vc = __riscv_vle32_v_f32m1(out+i*N+j, vl);
          vc = __riscv_vfmacc_vf_f32m1(vc, a, vb, vl);
          __riscv_vse32_v_f32m1(out+i*N+j, vc, vl);
          j += (int)vl;
        }
      }
}
#else
static void kernel(float *out) {scalar_gemm(out);}
#endif


int main(void) {
    init_data();

    // Resultado de referencia escalar
    scalar_gemm(REF);

    // Resultado del kernel que estamos evaluando
    kernel(C);

    double max_error = 0.0;
    double checksum = 0.0;
    double suma_errores_cuadrados = 0.0;

    int elementos_diferentes = 0;
    int elementos_no_finitos = 0;

    for (int i = 0; i < N*N; ++i) {

        double referencia = (double)REF[i];
        double resultado = (double)C[i];

        if (!isfinite(referencia) || !isfinite(resultado)) {
            elementos_no_finitos++;
            continue;
        }

        double diferencia = referencia - resultado;
        double error = fabs(diferencia);

        if (error > max_error) {
            max_error = error;
        }

        if (REF[i] != C[i]) {
            elementos_diferentes++;
        }

        suma_errores_cuadrados += diferencia * diferencia;
        checksum += resultado;
    }

    double rmse = sqrt(suma_errores_cuadrados / (N*N));

#ifdef USE_RVV
    const char *modo = "RVV optimizado";
#else
    const char *modo = "escalar";
#endif

    printf("\n===== RESULTADOS GEMM =====\n");
    printf("Modo: %s\n", modo);
    printf("Dimension: %d x %d\n", N, N);
    printf("Checksum: %.15f\n", checksum);
    printf("Error maximo: %.15e\n", max_error);
    printf("RMSE: %.15e\n", rmse);
    printf("Elementos diferentes: %d de %d\n",
           elementos_diferentes, N*N);
    printf("Elementos no finitos: %d\n",
           elementos_no_finitos);
    printf("===========================\n");

    return (elementos_no_finitos > 0 ||
            max_error > 0.001) ? 1 : 0;
}
