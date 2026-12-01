#define _CRT_SECURE_NO_WARNINGS
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

// ---------------------------------------------------------------------------
// IDENTIFICACAO DA VERSAO: sequencial
// ---------------------------------------------------------------------------
#ifndef _OPENMP
#error "Use /openmp (MSVC) ou -fopenmp (GCC) para disponibilizar omp_get_wtime"
#endif

#define VERSAO "sequencial"
_Static_assert(sizeof(int) == sizeof(int32_t), "A matriz requer inteiros de 32 bits");
#define ARQ_BIN "mandelbrot_sequencial.bin"
#define ARQ_PPM "mandelbrot_sequencial.ppm"
#define ARQ_CSV "metricas_sequencial.csv"

// ---------------------------------------------------------------------------
// PARAMETROS DO PROBLEMA (identicos nas versoes sequencial e OpenMP)
// ---------------------------------------------------------------------------

// Resolucao sobrescrevivel na compilacao: -DWIDTH=8192 -DHEIGHT=8192
#ifndef WIDTH
#define WIDTH 4096
#endif
#ifndef HEIGHT
#define HEIGHT 4096
#endif

// Caso obrigatorio (vale dos cavalos-marinhos): compile com -DCASO_ZOOM
#ifdef CASO_ZOOM
#define MAX_ITER 5000
#define REAL_A (-0.743643887 - 0.0015)
#define REAL_B -0.742143887
#define IMAG_A 0.130325904
#define IMAG_B 0.133325904
#else
#define MAX_ITER 1000
#define REAL_A -2.0 // INTERVALO REAL
#define REAL_B 1.0 // INTERVALO REAL
#define IMAG_A -1.5 // INTERVALO IMAGINÁRIO
#define IMAG_B 1.5 // INTERVALO IMAGINÁRIO
#endif

#if WIDTH < 2 || HEIGHT < 2
#error "WIDTH e HEIGHT precisam ser maiores ou iguais a 2"
#endif

typedef struct {
    int R;
    int G;
    int B;
} Cor;

typedef struct {
    double tempoRegiao;                 // T(n,p): regiao de calculo inteira
    int threads;                        // threads que realmente participaram
    double tMin, tMedio, tMax, flb;     // tempo por thread; flb = (tMax - tMin) / tMax
    long long wMin, wMax;               // iteracoes (trabalho) por thread
    double wMedio;                      // media (pode ser fracionaria)
} Metricas;

double mapear_real(int x);
double mapear_imaginario(int y);
int* alocaImagem1D(int nLin, int nCol);
int** alocaImagem2D(int* img1D, int nLin, int nCol);
void mandelbrot(int** img2D, int nLin, int nCol, Metricas *m);
int calculaMandelbrot(double cr, double ci);
void obterSchedule(const char **nome, int *chunk);
int salvarPPM(int **img2D, int nLin, int nCol);
Cor mapear_pixel(int iteracoes);
int salvarBinario(int *img1D, int nLin, int nCol);
int salvarMetricas(const Metricas *m, double tempoEscrita);
double tempoAgora(void);

// Uso: <programa>        -> grava so o .bin
//      <programa> ppm    -> grava .bin e .ppm
int main(int argc, char **argv) {
    int gravarPPM = (argc > 1 && strcmp(argv[1], "ppm") == 0);

    if ((size_t)WIDTH > SIZE_MAX / sizeof(int) / HEIGHT ||
        (size_t)HEIGHT > SIZE_MAX / sizeof(int*) ||
        (uint64_t)WIDTH * HEIGHT > INT64_MAX / (uint64_t)MAX_ITER) {
        fputs("Resolucao grande demais.\n", stderr);
        return EXIT_FAILURE;
    }
    int* img1D = alocaImagem1D(HEIGHT, WIDTH);
    int** img2D = alocaImagem2D(img1D, HEIGHT, WIDTH);

    if (img1D == NULL || img2D == NULL) {
        printf("Erro ao alocar imagem.\n");
        free(img2D);
        free(img1D);
        return 1;
    }

    Metricas m;
    mandelbrot(img2D, HEIGHT, WIDTH, &m);

    double inicioEscrita = tempoAgora();
    int ok = salvarBinario(img1D, HEIGHT, WIDTH);
    if (ok && gravarPPM) ok = salvarPPM(img2D, HEIGHT, WIDTH);
    double tempoEscrita = tempoAgora() - inicioEscrita;

    printf("Versao: %s\n", VERSAO);
    printf("Threads: %d\n", m.threads);
    printf("Tempo de calculo: %.6f segundos\n", m.tempoRegiao);
    printf("Tempo de escrita: %.6f segundos\n", tempoEscrita);
    printf("F_LB: %.4f (Tmin=%.6f s, Tmax=%.6f s)\n", m.flb, m.tMin, m.tMax);

    if (ok) ok = salvarMetricas(&m, tempoEscrita);
    if (!ok) fputs("Falha ao gravar uma saida sequencial.\n", stderr);

    free(img2D);
    free(img1D);

    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}

double mapear_real(int x) {
    if (x == WIDTH - 1) return REAL_B;
    return REAL_A + (((REAL_B - REAL_A) / (WIDTH - 1)) * x);
}

double mapear_imaginario(int y) {
    if (y == HEIGHT - 1) return IMAG_B;
    return IMAG_A + (((IMAG_B - IMAG_A) / (HEIGHT - 1)) * y);
}

int* alocaImagem1D(int nLin, int nCol) {
    int* img1D = (int*)calloc((size_t)nLin * nCol, sizeof(int));
    
    if(img1D != NULL) return img1D;
    
    return NULL;
}

int** alocaImagem2D(int* img1D, int nLin, int nCol) {
    int** img2D = (int**)calloc(nLin, sizeof(int*));

    if (img1D == NULL || img2D == NULL) {
        free(img2D);
        return NULL;
    }

    for (int i = 0; i < nLin; i++) {
        img2D[i] = &img1D[(size_t)i * nCol];
    }

    return img2D;
}

int calculaMandelbrot(double cr, double ci) {
    double zReal = 0;
    double zImag = 0;
    double zRealN = 0;
    double zImagN = 0;

    for(int i = 0; i < MAX_ITER; i++) {
        const double imag2 = zImag * zImag;
        const double produto = zReal * zImag;
#ifdef MB_SEM_FMA
        zRealN = ((zReal * zReal) - imag2) + cr;
        zImagN = (produto + produto) + ci;
#else
        zRealN = fma(zReal, zReal, -imag2) + cr;
        zImagN = fma(zReal, zImag, produto) + ci;
#endif
        if (((zRealN * zRealN) + (zImagN * zImagN)) > 4.0) return i;
        zReal = zRealN;
        zImag = zImagN;
    }

    return MAX_ITER;
}

// ---------------------------------------------------------------------------
// NUCLEO DE CALCULO DA VERSAO
// ---------------------------------------------------------------------------
void mandelbrot(int** img2D, int nLin, int nCol, Metricas *m) {
    long long trabalho = 0;

    double inicio = tempoAgora();

    for (int y = 0; y < nLin; y++) {
        double ci = mapear_imaginario(y);

        for (int x = 0; x < nCol; x++) {
            double cr = mapear_real(x);
            int iter = calculaMandelbrot(cr, ci);

            img2D[y][x] = iter;

            trabalho += iter + (iter < MAX_ITER);
        }
    }

    double tempo = tempoAgora() - inicio;

    // Com 1 thread, tudo e trivialmente "balanceado" (F_LB = 0)
    m->tempoRegiao = tempo;
    m->threads = 1;
    m->tMin = m->tMedio = m->tMax = tempo;
    m->flb = 0.0;
    m->wMin = m->wMax = trabalho;
    m->wMedio = (double)trabalho;
}

void obterSchedule(const char **nome, int *chunk) {
    *nome = "nenhum";
    *chunk = 0;
}

// ---------------------------------------------------------------------------
// SAIDAS E METRICAS (identicas nas versoes sequencial e OpenMP)
// ---------------------------------------------------------------------------

int salvarPPM(int **img2D, int nLin, int nCol) {
    FILE *arquivo = fopen(ARQ_PPM, "w");

    if (arquivo == NULL) {
        printf("Erro ao criar arquivo PPM.\n");
        return 0;
    }

    fprintf(arquivo, "P3\n");
    fprintf(arquivo, "%d %d\n", nCol, nLin);
    fprintf(arquivo, "255\n");

    for (int y = 0; y < nLin; y++) {
        for (int x = 0; x < nCol; x++) {
            int iteracoes = img2D[y][x];
            Cor pixel;

            if (iteracoes == MAX_ITER) {
                pixel.R = 0;
                pixel.G = 0;
                pixel.B = 0;
            }
            else pixel = mapear_pixel(iteracoes);

            fprintf(arquivo, "%d %d %d ", pixel.R, pixel.G, pixel.B);
        }
        fprintf(arquivo, "\n");
    }

    const int falhou = ferror(arquivo);
    return fclose(arquivo) == 0 && !falhou;
}

Cor mapear_pixel(int iteracoes) {
    Cor pixel;

    double t = log(iteracoes + 2.0) / log(MAX_ITER + 1.0);

    pixel.R = (int)(255 * t * t);
    pixel.G = (int)(100 * t * t * t);
    pixel.B = (int)(255 * t);

    return pixel;
}

int salvarBinario(int *img1D, int nLin, int nCol) {
    FILE *arquivo = fopen(ARQ_BIN, "wb");

    if (arquivo == NULL) {
        printf("Erro ao criar arquivo binario.\n");
        return 0;
    }

    size_t total = (size_t)nLin * nCol;
    size_t escritos = fwrite(img1D, sizeof(int), total, arquivo);

    if (escritos != total) {
        printf("Erro ao escrever matriz no arquivo binario.\n");
        fclose(arquivo);
        return 0;
    }

    const int falhou = ferror(arquivo);
    return fclose(arquivo) == 0 && !falhou;
}

int salvarMetricas(const Metricas *m, double tempoEscrita) {
    FILE *arquivo = fopen(ARQ_CSV, "a+");

    if (arquivo == NULL) {
        printf("Erro ao abrir arquivo de metricas.\n");
        return 0;
    }

    const char *nomeSchedule;
    int chunk;
    obterSchedule(&nomeSchedule, &chunk);

    const long tamanho = fseek(arquivo, 0, SEEK_END) == 0 ? ftell(arquivo) : -1;
    if (tamanho < 0) {
        fclose(arquivo);
        return 0;
    }

    if (tamanho == 0) {
        fprintf(
            arquivo,
            "versao,threads,schedule,chunk,width,height,max_iter,"
            "real_a,real_b,imag_a,imag_b,"
            "tempo_calculo_s,tempo_escrita_s,"
            "carga_min,carga_media,carga_max,fator_balanceamento,"
            "trabalho_min,trabalho_media,trabalho_max\n"
        );
    }

    fprintf(
        arquivo,
        "%s,%d,%s,%d,%d,%d,%d,"
        "%.17g,%.17g,%.17g,%.17g,"
        "%.9f,%.9f,"
        "%.9f,%.9f,%.9f,%.6f,"
        "%.0f,%.3f,%.0f\n",
        VERSAO,
        m->threads,
        nomeSchedule,
        chunk,
        WIDTH,
        HEIGHT,
        MAX_ITER,
        REAL_A,
        REAL_B,
        IMAG_A,
        IMAG_B,
        m->tempoRegiao,
        tempoEscrita,
        m->tMin,
        m->tMedio,
        m->tMax,
        m->flb,
        (double)m->wMin,
        m->wMedio,
        (double)m->wMax
    );

    const int falhou = ferror(arquivo);
    return fclose(arquivo) == 0 && !falhou;
}

double tempoAgora(void) {
    return omp_get_wtime();
}
