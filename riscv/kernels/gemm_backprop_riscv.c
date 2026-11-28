/* GEMM FP32 de retropropagacion: mismas formulas/datos que backprop_gemm_cnn.py.
 * Entradas: archivos binarios de exportar_backprop_riscv.py.
 * No calcula entrenamiento completo: solo forward, dW y dX (GEMM im2col equivalente).
 * Usa el mismo patron escalar / RVV basic / RVV optimized de gemm_bloques_cnn.c.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#ifdef USE_RVV
#include <riscv_vector.h>
#endif

static void scalar_gemm(const float *a, const float *b, float *c, int m, int kmax, int n) {
    memset(c, 0, (size_t)m * n * sizeof(*c));
    for (int i=0; i<m; ++i)
        for (int k=0; k<kmax; ++k) {
            float av=a[(size_t)i*kmax+k];
            for (int j=0; j<n; ++j)
                c[(size_t)i*n+j] += av*b[(size_t)k*n+j];
        }
}
#ifdef USE_RVV
static void rvv_basic(const float *a, const float *b, float *c, int m, int kmax, int n) {
    memset(c, 0, (size_t)m * n * sizeof(*c));
    for (int i=0; i<m; ++i)
        for (int k=0; k<kmax; ++k) {
            float av=a[(size_t)i*kmax+k];
            for (int j=0; j<n;) {
                size_t vl=__riscv_vsetvl_e32m1((size_t)(n-j));
                vfloat32m1_t vb=__riscv_vle32_v_f32m1(b+(size_t)k*n+j,vl);
                vfloat32m1_t vc=__riscv_vle32_v_f32m1(c+(size_t)i*n+j,vl);
                vc=__riscv_vfmacc_vf_f32m1(vc,av,vb,vl);
                __riscv_vse32_v_f32m1(c+(size_t)i*n+j,vc,vl);
                j+=(int)vl;
            }
        }
}
static void rvv_optimized(const float *a, const float *b, float *c, int m, int kmax, int n) {
    memset(c, 0, (size_t)m*n*sizeof(*c));
    for (int i=0; i<m; ++i)
        for (int j=0; j<n;) {
            size_t vl=__riscv_vsetvl_e32m1((size_t)(n-j));
            vfloat32m1_t vc=__riscv_vle32_v_f32m1(c+(size_t)i*n+j,vl);
            for (int k=0; k<kmax; ++k) {
                float av=a[(size_t)i*kmax+k];
                vfloat32m1_t vb=__riscv_vle32_v_f32m1(b+(size_t)k*n+j,vl);
                vc=__riscv_vfmacc_vf_f32m1(vc,av,vb,vl);
            }
            __riscv_vse32_v_f32m1(c+(size_t)i*n+j,vc,vl);
            j+=(int)vl;
        }
}
#endif

static int read_checked(void *dst, size_t elems, size_t size, FILE *f) {
    return fread(dst, size, elems, f)==elems;
}

int main(int argc, char **argv) {
    if (argc!=3) {
        fprintf(stderr,"Uso: %s archivo.bin scalar|basic|optimized\n",argv[0]);
        return 2;
    }
    const char *mode=argv[2];
    FILE *f=fopen(argv[1],"rb");
    if (!f) { perror(argv[1]); return 2; }
    char magic[8];
    uint32_t dims[3];
    if (!read_checked(magic,8,1,f) || memcmp(magic,"RVVGEMM1",8) ||
        !read_checked(dims,3,sizeof(uint32_t),f)) {
        fprintf(stderr,"Formato de entrada incorrecto\n"); fclose(f); return 2;
    }
    int m=(int)dims[0],k=(int)dims[1],n=(int)dims[2];
    if (m<=0 || k<=0 || n<=0 || m>4096 || k>4096 || n>4096) {
        fprintf(stderr,"Dimensiones fuera del rango de esta prueba\n"); fclose(f); return 2;
    }
    size_t na=(size_t)m*k, nb=(size_t)k*n, nc=(size_t)m*n;
    float *a=malloc(na*sizeof(float)), *b=malloc(nb*sizeof(float));
    float *ref=malloc(nc*sizeof(float)), *c=malloc(nc*sizeof(float));
    if (!a || !b || !ref || !c) {
        fprintf(stderr,"Error de memoria\n"); fclose(f);
        free(a); free(b); free(ref); free(c); return 2;
    }
    if (!read_checked(a,na,sizeof(float),f) || !read_checked(b,nb,sizeof(float),f) ||
        !read_checked(ref,nc,sizeof(float),f)) {
        fprintf(stderr,"Archivo de matrices incompleto\n"); fclose(f);
        free(a); free(b); free(ref); free(c); return 2;
    }
    fclose(f);
    if (strcmp(mode,"scalar")==0) {
        scalar_gemm(a,b,c,m,k,n);
#ifdef USE_RVV
    } else if (strcmp(mode,"basic")==0) {
        rvv_basic(a,b,c,m,k,n);
    } else if (strcmp(mode,"optimized")==0) {
        rvv_optimized(a,b,c,m,k,n);
#endif
    } else {
        fprintf(stderr,"Modo no disponible en este ejecutable: %s\n",mode);
        free(a); free(b); free(ref); free(c); return 2;
    }

    double maxabs=0.0,ssq=0.0,checksum=0.0;
    int exact_diff=0, outside=0, nonfinite=0;
    for (size_t p=0; p<nc; ++p) {
        double v=(double)c[p],r=(double)ref[p];
        if (!isfinite(v) || !isfinite(r)) { nonfinite++; continue; }
        double err=fabs(v-r);
        if (err>maxabs) maxabs=err;
        ssq+=err*err; checksum+=v;
        if (c[p]!=ref[p]) exact_diff++;
        if (err > 1e-4 + 1e-4*fabs(r)) outside++;
    }
    printf("modo=%s GEMM=(%dx%d)@(%dx%d) MAC=%llu\n",mode,m,k,k,n,
        (unsigned long long)m*(unsigned long long)k*(unsigned long long)n);
    printf("checksum=%.15f error_max_vs_numpy=%.15e rmse_vs_numpy=%.15e\n",
        checksum,maxabs,sqrt(ssq/(double)nc));
    printf("diferencias_exactas_vs_numpy=%d/%zu fuera_tolerancia=%d no_finitos=%d\n",
        exact_diff,nc,outside,nonfinite);
    free(a); free(b); free(ref); free(c);
    return (outside || nonfinite) ? 1 : 0;
}
