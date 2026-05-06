#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>   // AVX512
#include <linux/time.h>

#define N 256

//VERSION NAIVE
void matmul_naive(const float *A, const float *B, float *C, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) {
                sum += A[i*n + k] * B[k*n + j];
            }
            C[i*n + j] = sum;
        }
    }
}

//VERSION AVX512
void matmul_avx512(const float *A, const float *B, float *C, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j += 16) {
            __m512 sum = _mm512_set1_ps(0.0f);

            for (int k = 0; k < n; k++) {
                __m512 b = _mm512_loadu_ps(&B[k*n + j]);
                __m512 a = _mm512_set1_ps(A[i*n + k]);
                sum = _mm512_fmadd_ps(a, b, sum);
            }
            _mm512_storeu_ps(&C[i*n + j], sum);
        }
    }
}

//UTILITAIRES
void init_matrices(float *A, float *B, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A[i*n + j] = (float)(i + j);
            B[i*n + j] = (float)(i - j);
        }
    }
}

float max_abs_diff(const float *X, const float *Y, int n) {
    float maxdiff = 0.0f;
    for (int i = 0; i < n*n; i++) {
        float d = fabsf(X[i] - Y[i]);
        if (d > maxdiff) maxdiff = d;
    }
    return maxdiff;
}

double elapsed_ms(struct timespec t0, struct timespec t1) {
    return (t1.tv_sec - t0.tv_sec) * 1000.0 +
           (t1.tv_nsec - t0.tv_nsec) / 1e6;
}

int main(void) {
    float *A  = malloc(N*N*sizeof(float));
    float *B  = malloc(N*N*sizeof(float));
    float *C1 = malloc(N*N*sizeof(float));  // naive
    float *C2 = malloc(N*N*sizeof(float));  // AVX512

    if (!A || !B || !C1 || !C2) {
        fprintf(stderr, "Erreur d'allocation\n");
        return 1;
    }

    init_matrices(A, B, N);

    struct timespec t0, t1;

    //NAIVE
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matmul_naive(A, B, C1, N);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double t_naive = elapsed_ms(t0, t1);

    //AVX512
    clock_gettime(CLOCK_MONOTONIC, &t0);
    matmul_avx512(A, B, C2, N);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double t_avx = elapsed_ms(t0, t1);

    float err = max_abs_diff(C1, C2, N);

    printf("C1[0,0] (naive)     = %f\n", C1[0]);
    printf("C2[0,0] (AVX-512)   = %f\n", C2[0]);
    printf("Erreur max          = %g\n", err);
    printf("Temps naive         = %.2f ms\n", t_naive);
    printf("Temps AVX-512       = %.2f ms\n", t_avx);
    printf("Speedup theorique   = %.2fx\n", t_naive / t_avx);

    free(A); free(B); free(C1); free(C2);
    return 0;
}
/*pour tester:
gcc -O3 -mavx512f matmul.c -o matmul

cd sde-external-9.58.0-2025-06-16-lin

./sde64 -icl -- /mnt/c/Users/admin/OneDrive/Bureau/Perpi/M1/architecture/projet_taibi/exo1/matmul
*/