/*
 * DEC107 - Processamento Paralelo - Projeto 1, Etapa 3 (CUDA)
 * Conjunto de Mandelbrot por escape-time em GPU.
 *
 * VISAO GERAL
 *
 *   Roteiro de 5 passos (Aula 12), executado em mb_executar_pipeline():
 *     1. cudaMalloc da matriz de contagens no device (int32, row-major);
 *     2. H->D: apenas os parametros da regiao, em memoria __constant__
 *        (cudaMemcpyToSymbol) - o problema nao tem dados de entrada;
 *     3. lancamento do kernel de escape-time;
 *     4. D->H da matriz para um buffer pinned (cudaMallocHost) ou paginavel;
 *     5. cudaFree / cudaFreeHost.
 *
 *   Variantes de kernel (--kernel), todas com a MESMA aritmetica (mb_iterar):
 *     pixel       1 thread = 1 pixel, grade 2D, bloco BXxBY. O warp
 *                          so termina quando sua lane mais lenta escapa.
 *     dinamico    blocos persistentes + contador atomico global que
 *                          distribui ladrilhos do tamanho do bloco (analogo ao
 *                          schedule(dynamic, 1) da Etapa 1).
 *     realocacao  threads persistentes: a cada rodada de --rodada
 *                          iteracoes, as lanes que terminaram seu pixel pegam
 *                          outro da fila (um atomicAdd por warp), reduzindo
 *                          lanes ociosas (mitigacao da divergencia de warps).
 *   Os kernels persistentes usam blocos_ativos_por_SM x SMs blocos (ocupacao
 *   maxima), salvo --blocos-persistentes.
 *
 *   Medicao (Aula 13): cudaEvent separando H2D, kernel e D2H;
 *   aquecimento descartado; N repeticoes no mesmo processo; setup e escrita
 *   em disco reportados a parte.
 *   Divergencia: eficiencia SIMT = trabalho_total / (32 x passos de
 *   warp), em que passos de warp e a soma, sobre os warps, das iteracoes do
 *   laco de escape que o warp executou. Em pixel/dinamico os warps tem
 *   pixels fixos e o valor e exato, calculado no host a partir da matriz;
 *   em realocacao ele e contado no device.
 *   --faixas N: a imagem e dividida em N faixas de linhas. Os kernels
 *     ficam no stream padrao, em sequencia; a copia D2H de cada faixa vai
 *     para um segundo stream assim que o kernel dela termina, e com host
 *     pinned se sobrepoe ao kernel da faixa seguinte. Tambem limita a duracao
 *     de cada lancamento (watchdog/TDR do Windows em GPU com monitor).
 *     --sem-sobreposicao: controle do experimento, mesmas faixas mas todas as
 *     copias so depois do ultimo kernel.
 *   --perfil: execucao EXTRA, instrumentada, depois das repeticoes
 *     medidas. Cada bloco grava SM (%smid), inicio/fim (%globaltimer, ns),
 *     ciclos (clock64) e iteracoes. FBC = (Tmax - Tmin) / Tmax, com T = tempo
 *     de atividade de cada SM (primeiro inicio ate o ultimo fim dos blocos
 *     que rodaram nele); tambem sobre o trabalho (iteracoes) por SM.
 *   --sms K: kernels persistentes usando so K SMs (os blocos que
 *     caem nos demais saem sem trabalhar), para a escalabilidade forte com
 *     SMs como "processadores". Os ids de SM sao descobertos por um kernel
 *     de sondagem, porque %smid nao e garantidamente contiguo.
 *
 * CORRETUDE: a matriz segue a referencia Python (indice de escape i
 * e MAX_ITER para pontos que nao escapam). A baseline reproduz as duas
 * operacoes fundidas do caminho complex128 vetorial do NumPy com FMA.
 * -DMB_SEM_FMA habilita a variante de diagnostico com arredondamentos separados.
 *
 * Exemplo: nvcc -O3 -arch=sm_120 --fmad=false -o mandelbrot_cuda src/mandelbrot_cuda.cu
 *
 * MB_EMULADOR_CPU: definida apenas pelo teste em CPU (sem GPU), que troca a
 * leitura de %smid e %globaltimer (PTX) por funcoes do emulador.
 */

/* O .cu e compilado como C++: alguns inttypes.h so definem PRIu64 & cia.
   em C++ com esta macro, que precisa vir antes de qualquer include. */
#ifndef __STDC_FORMAT_MACROS
#define __STDC_FORMAT_MACROS
#endif
#ifdef _WIN32
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <cuda_runtime.h>

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <string>
#include <vector>
#else
#include <time.h>
#endif

#define MB_VERSAO "cuda"
#define MB_CAMINHO_MAX 512
#define MB_REPETICOES_MAX 1000
#define MB_LIMITE_PERCENTUAL 0.01    /* % maximo de pixels divergentes (5.5) */
#define MB_LIMITE_DIFERENCA 1        /* diferenca maxima admitida, em iteracoes */
#define MB_SAIDA_CORRETUDE_FALHOU 3  /* codigo de saida se --referencia reprovar */
#define MB_WARP 32                   /* tamanho do warp em todas as GPUs NVIDIA */
#define MB_MASCARA_CHEIA 0xffffffffu /* as 32 lanes participam do voto/troca */
#define MB_RODADA_PADRAO 32          /* iteracoes entre realocacoes */
#define MB_FAIXAS_MAX 256            /* limite de --faixas (eventos por faixa) */
#define MB_SMID_PALAVRAS 8           /* mascara de SMs permitidos: ids 0..255 */
#define MB_SONDA_NS 200000ull        /* sondagem: cada bloco fica 200 us residente */
#define MB_SONDA_CICLOS_MAX 100000000LL /* ...ou no maximo ~0,1 s de ciclos */

/* Identifica a aritmetica do escape-time (mesma etiqueta da Etapa 2). */
#ifdef MB_SEM_FMA
#define MB_ARITMETICA "professor-i-v2-sem-fma"
#else
#define MB_ARITMETICA "professor-i-v2-fma"
#endif

/* ===== Verificacao de erros CUDA (Aula 12: "macro em toda chamada") ===== */

static void mb_verificar_cuda(cudaError_t codigo, const char *operacao,
                              const char *arquivo, int linha)
{
    if (codigo != cudaSuccess) {
        fprintf(stderr, "Erro CUDA em %s (%s:%d): %s\n",
                operacao, arquivo, linha, cudaGetErrorString(codigo));
        if (codigo == cudaErrorLaunchTimeout)
            fprintf(stderr, "O kernel passou do limite de tempo do sistema (TDR do "
                            "Windows em GPU com monitor). Divida-o com --faixas N.\n");
        exit(EXIT_FAILURE);
    }
}

#define CUDA_VERIFICAR(chamada) \
    mb_verificar_cuda((chamada), #chamada, __FILE__, __LINE__)

/* ===== Tipos ===== */

typedef enum { MB_PADRAO = 0, MB_ZOOM = 1 } MbCaso;
typedef enum {
    MB_KERNEL_PIXEL = 0,
    MB_KERNEL_DINAMICO = 1,
    MB_KERNEL_REALOCACAO = 2
} MbKernel;
typedef enum { MB_HOST_PINNED = 0, MB_HOST_PAGINAVEL = 1 } MbMemoriaHost;

typedef struct {
    int width;
    int height;
    int max_iter;
    int caso;
    int ppm;
    int kernel;
    int bloco_x;
    int bloco_y;
    int repeticoes;
    int aquecimento;
    int dispositivo;
    int memoria_host;
    int rodada;               /* realocacao: iteracoes entre realocacoes */
    int blocos_persistentes;  /* dinamico/realocacao; 0 = ocupacao maxima */
    int faixas;               /* faixas de linhas (kernel + D2H por faixa) */
    int sms;                  /* persistentes: usar so K SMs; 0 = todos */
    int perfil;               /* execucao extra instrumentada (FBC) */
    int sem_sobreposicao;     /* controle: D2H so depois do ultimo kernel */
    double real_a;
    double real_b;
    double imag_a;
    double imag_b;
    char saida[MB_CAMINHO_MAX];
    char referencia[MB_CAMINHO_MAX];  /* .bin opcional do sequencial */
} MbConfig;

/* Lidos por todas as threads e nunca escritos no device: memoria constante,
   cujo cache faz broadcast quando o warp inteiro le o mesmo endereco. */
typedef struct {
    double real_a;
    double imag_a;
    double real_b, imag_b;
    double passo_real;  /* (real_b - real_a) / (width - 1), como no sequencial */
    double passo_imag;  /* (imag_b - imag_a) / (height - 1) */
    int width;
    int height;
    int max_iter;
    int rodada;                 /* realocacao */
    unsigned int ladrilhos_x;   /* dinamico: ladrilhos BXxBY por linha */
    int restringir_sms;         /* --sms: so os SMs marcados trabalham */
    unsigned int sms_permitidos[MB_SMID_PALAVRAS];  /* bit i = %smid i */
} MbParametros;

/* Estado no device dos kernels persistentes: um por faixa, zerado antes de
   cada execucao. A fila cobre so os ladrilhos/pixels da faixa. */
typedef struct {
    unsigned int fila;               /* proximo ladrilho/pixel a distribuir */
    unsigned int reservado;
    unsigned long long passos_warp;  /* realocacao: soma dos passos de warp */
} MbContadores;

/* --perfil: um registro por bloco lancado. */
typedef struct {
    unsigned long long inicio_ns;  /* %globaltimer: relogio global da GPU */
    unsigned long long fim_ns;
    unsigned long long ciclos;     /* clock64() do SM do bloco */
    unsigned long long trabalho;   /* iteracoes somadas das threads do bloco */
    unsigned int pixels;
    unsigned int sm;               /* %smid */
    unsigned int ativo;            /* 0: saiu sem trabalhar (SM fora de --sms) */
    unsigned int reservado;
} MbRegistroBloco;

/* Somas do bloco na instrumentacao (memoria compartilhada). */
typedef struct {
    unsigned long long trabalho;
    unsigned int pixels;
} MbSomaBloco;

/* Tempos de uma execucao do pipeline (segundos). */
typedef struct {
    double h2d;
    double kernel;      /* soma dos intervalos dos kernels das faixas */
    double d2h;         /* soma das copias D2H das faixas */
    double total;       /* GPU: inicio da H2D ate o fim da ultima D2H (eventos) */
    double total_host;  /* relogio do host em volta do mesmo intervalo */
    uint64_t hash;      /* FNV-1a da matriz: determinismo entre repeticoes */
    uint64_t passos_warp;  /* iteracoes executadas somadas sobre os warps */
} MbTempos;

typedef enum {
    MB_T_H2D, MB_T_KERNEL, MB_T_D2H, MB_T_TOTAL, MB_T_TOTAL_HOST, MB_T_PASSOS,
    MB_T_SOBREPOSTO
} MbCampoTempo;

typedef struct {
    cudaDeviceProp prop;
    int clock_khz;
    int clock_memoria_khz;
    int barramento_bits;
    int motores_copia;
    int limite_tempo_kernel;  /* watchdog do SO (TDR no Windows) ativo? */
    int razao_fp32_fp64;      /* desempenho FP32 / FP64 (ex.: 64 em GeForce) */
    int versao_driver;
    int versao_runtime;
} MbDispositivo;

typedef struct {
    int registradores;       /* por thread */
    size_t memoria_local;    /* bytes por thread (spill) */
    size_t memoria_compartilhada;
    size_t memoria_constante;
    int max_threads_bloco;   /* limite real do kernel compilado */
    int versao_binario;      /* ex.: 86 = sm_86, definido por -arch */
    int versao_ptx;
    int blocos_por_sm;       /* blocos residentes simultaneos por SM */
    double ocupacao_teorica; /* warps ativos / warps maximos por SM */
} MbKernelInfo;

/* Plano de execucao montado no setup e reutilizado em todas as repeticoes. */
typedef struct {
    int faixas;               /* efetivas (<= --faixas) */
    int linhas_faixa;         /* multiplo de bloco_y; a ultima pode ser menor */
    dim3 bloco;
    dim3 grade_persistente;   /* dinamico/realocacao */
    cudaStream_t copia;       /* D2H; os kernels ficam no stream padrao */
    int eventos;              /* quantos eventos ja foram criados */
    cudaEvent_t inicio, h2d;
    cudaEvent_t kernel_ini[MB_FAIXAS_MAX];
    cudaEvent_t kernel_fim[MB_FAIXAS_MAX];
    cudaEvent_t copia_ini[MB_FAIXAS_MAX];
    cudaEvent_t copia_fim[MB_FAIXAS_MAX];
    MbContadores *d_contadores;  /* um por faixa (persistentes) */
    MbRegistroBloco *d_perfil;   /* NULL sem --perfil */
    size_t registros;            /* blocos lancados, somando as faixas */
} MbExecucao;

/* Agregado por SM do --perfil. */
typedef struct {
    unsigned int blocos;
    uint64_t pixels;
    uint64_t trabalho;
    unsigned long long inicio_ns;
    unsigned long long fim_ns;
} MbSmPerfil;

typedef struct {
    int executado;
    int sms_usados;           /* SMs com ao menos um bloco ativo */
    double tempo_kernel;      /* evento, na execucao instrumentada */
    double tempo_sm_max;      /* atividade do SM mais ocupado (s) */
    double tempo_sm_min;
    double fbc_sm_tempo;      /* (Tmax - Tmin) / Tmax entre SMs */
    double fbc_sm_trabalho;   /* idem com iteracoes por SM */
    double fbc_bloco_tempo;   /* idem entre blocos (heterogeneidade) */
} MbResumoPerfil;

typedef struct {
    int executada;
    uint64_t divergentes;
    uint64_t diferenca_um;
    int64_t diferenca_maxima;
    double percentual;
    int dentro_limites;
} MbComparacao;

/* ===== Codigo do device ===== */

__constant__ MbParametros c_param;

/* Desativa a contracao implicita no device. As chamadas explicitas a fma()
   reproduzem os pontos de fusao da multiplicacao complexa vetorial. */
#if defined(__CUDA_ARCH__)
#define MB_MUL(a, b) __dmul_rn((a), (b))
#define MB_ADD(a, b) __dadd_rn((a), (b))
#define MB_SUB(a, b) __dadd_rn((a), -(b))
#else
#define MB_MUL(a, b) ((a) * (b))
#define MB_ADD(a, b) ((a) + (b))
#define MB_SUB(a, b) ((a) - (b))
#endif

__host__ __device__ __forceinline__
double mb_coordenada(double origem, double fim, double passo, int indice, int n)
{
    /* Como np.linspace, fixa o ultimo ponto no limite informado. */
    if (indice == n - 1) return fim;
    return MB_ADD(origem, MB_MUL(passo, (double)indice));
}

/* Orbita de um pixel. Em realocacao ela sobrevive entre rodadas. */
typedef struct {
    double zr, zi;
    /* zr*zr e zi*zi do teste de escape anterior, reaproveitados: os mesmos
       operandos geram os mesmos produtos, logo o resultado nao muda. */
    double zr2, zi2;
    int i;  /* iteracoes ja concluidas sem escapar */
} MbOrbita;

/* Uma iteracao z <- z^2 + c com o teste de escape. Devolve 1 se escapou;
   caso contrario avanca a orbita. Unica copia da aritmetica: todos os
   kernels passam por aqui, logo produzem exatamente as mesmas contagens. */
__host__ __device__ __forceinline__
int mb_iterar(double cr, double ci, MbOrbita *o)
{
    const double produto = MB_MUL(o->zr, o->zi);
#ifdef MB_SEM_FMA
    const double nr = MB_ADD(MB_SUB(o->zr2, o->zi2), cr);
    const double ni = MB_ADD(MB_ADD(produto, produto), ci);
#else
    /* complex128: arredonda zi*zi e zi*zr, funde o segundo produto
       com a soma/subtracao, e somente depois soma c. */
    const double nr = MB_ADD(fma(o->zr, o->zr, -o->zi2), cr);
    const double ni = MB_ADD(fma(o->zr, o->zi, produto), ci);
#endif
    const double nr2 = MB_MUL(nr, nr);
    const double ni2 = MB_MUL(ni, ni);
    if (MB_ADD(nr2, ni2) > 4.0) return 1;
    o->zr = nr;
    o->zi = ni;
    o->zr2 = nr2;
    o->zi2 = ni2;
    ++o->i;
    return 0;
}

__host__ __device__ __forceinline__
int mb_escape(double cr, double ci, int max_iter)
{
    MbOrbita o = {0.0, 0.0, 0.0, 0.0, 0};
    while (o.i < max_iter)
        if (mb_iterar(cr, ci, &o)) return o.i;
    return max_iter;
}

/* A orbita que escapa no indice i realizou i+1 atualizacoes. */
__host__ __device__ __forceinline__
int mb_iteracoes_executadas(int contagem, int max_iter)
{
    return contagem + (contagem < max_iter);
}

/* ----- Identificacao do SM e relogios (usados por --perfil e --sms) ----- */

__device__ __forceinline__ unsigned int mb_smid(void)
{
#ifdef MB_EMULADOR_CPU
    return mb_emu_smid();
#else
    unsigned int id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    return id;
#endif
}

/* Relogio global em ns, comum a todos os SMs (a resolucao real depende da
   GPU: em varias ele avanca em passos de ~1 us). */
__device__ __forceinline__ unsigned long long mb_relogio_global(void)
{
#ifdef MB_EMULADOR_CPU
    return mb_emu_relogio_ns();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

/* --sms: o bloco esta num SM escolhido? (igual para o bloco inteiro) */
__device__ __forceinline__ int mb_sm_permitido(void)
{
    if (!c_param.restringir_sms) return 1;
    __shared__ int permitido;
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned int id = mb_smid();
        permitido = id < 32u * MB_SMID_PALAVRAS &&
            ((c_param.sms_permitidos[id / 32u] >> (id % 32u)) & 1u) != 0u;
    }
    __syncthreads();
    return permitido;
}

__device__ __forceinline__ size_t mb_indice_bloco(void)
{
    return (size_t)blockIdx.y * gridDim.x + blockIdx.x;
}

/* Instrumentacao do --perfil. Todas as threads chamam as duas funcoes (ha
   __syncthreads); a thread 0 marca os relogios e grava o registro. */
__device__ __forceinline__ void mb_perfil_comecar(MbSomaBloco *soma,
                                                  unsigned long long *inicio_ns,
                                                  long long *inicio_ciclos)
{
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        soma->trabalho = 0ull;
        soma->pixels = 0u;
        *inicio_ns = mb_relogio_global();
        *inicio_ciclos = clock64();
    }
    __syncthreads();
}

__device__ __forceinline__ void mb_perfil_terminar(MbSomaBloco *soma,
                                                   unsigned long long inicio_ns,
                                                   long long inicio_ciclos,
                                                   unsigned long long trabalho,
                                                   unsigned int pixels,
                                                   MbRegistroBloco *perfil)
{
    atomicAdd(&soma->trabalho, trabalho);
    atomicAdd(&soma->pixels, pixels);
    __syncthreads();  /* o bloco so termina quando sua ultima thread termina */
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        MbRegistroBloco r;
        r.fim_ns = mb_relogio_global();
        r.ciclos = (unsigned long long)(clock64() - inicio_ciclos);
        r.inicio_ns = inicio_ns;
        r.trabalho = soma->trabalho;
        r.pixels = soma->pixels;
        r.sm = mb_smid();
        r.ativo = 1u;
        r.reservado = 0u;
        perfil[mb_indice_bloco()] = r;
    }
}

/* Bloco que caiu num SM fora de --sms: registra que saiu sem trabalhar. */
__device__ __forceinline__ void mb_perfil_inativo(MbRegistroBloco *perfil)
{
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        MbRegistroBloco r;
        r.inicio_ns = r.fim_ns = mb_relogio_global();
        r.ciclos = r.trabalho = 0ull;
        r.pixels = 0u;
        r.sm = mb_smid();
        r.ativo = 0u;
        r.reservado = 0u;
        perfil[mb_indice_bloco()] = r;
    }
}

/* ----- Kernels -----
   PERFIL=false e a versao medida; PERFIL=true so roda na execucao extra do
   --perfil. Como PERFIL e constante de compilacao, a versao medida nao tem
   nenhuma instrucao da instrumentacao. linha0/linhas delimitam a faixa. */

/* Um pixel por thread, indexacao 2D. threadIdx.x varia mais rapido e anda ao
   longo de x, entao threads vizinhas de um warp escrevem enderecos vizinhos
   (escrita coalescida). */
template <bool PERFIL>
__global__ void mb_kernel_pixel(int32_t *__restrict__ contagens, int linha0, int linhas,
                                MbRegistroBloco *__restrict__ perfil)
{
    __shared__ MbSomaBloco s_soma;
    unsigned long long inicio_ns = 0ull;
    long long inicio_ciclos = 0;
    if (PERFIL) mb_perfil_comecar(&s_soma, &inicio_ns, &inicio_ciclos);

    const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int ly = blockIdx.y * blockDim.y + threadIdx.y;
    int contagem = 0;
    const bool valido = x < (unsigned)c_param.width && ly < (unsigned)linhas;
    if (valido) {  /* threads excedentes nao calculam */
        const int y = linha0 + (int)ly;
        const double cr = mb_coordenada(c_param.real_a, c_param.real_b, c_param.passo_real, (int)x, c_param.width);
        const double ci = mb_coordenada(c_param.imag_a, c_param.imag_b, c_param.passo_imag, y, c_param.height);
        contagem = mb_escape(cr, ci, c_param.max_iter);
        contagens[(size_t)y * (size_t)c_param.width + (size_t)x] = (int32_t)contagem;
    }
    if (PERFIL)
        mb_perfil_terminar(&s_soma, inicio_ns, inicio_ciclos,
                           valido ? mb_iteracoes_executadas(contagem, c_param.max_iter) : 0,
                           valido ? 1u : 0u, perfil);
}

/* Distribuicao dinamica por ladrilhos. A grade tem so os blocos que cabem ao
   mesmo tempo na GPU; cada bloco pede o proximo ladrilho BXxBY da faixa ao
   contador (um atomicAdd por ladrilho) ate a fila acabar. O mapeamento
   thread -> pixel dentro do ladrilho e o mesmo de mb_kernel_pixel. */
template <bool PERFIL>
__global__ void mb_kernel_dinamico(int32_t *__restrict__ contagens, int linha0, int linhas,
                                   MbContadores *__restrict__ contadores,
                                   MbRegistroBloco *__restrict__ perfil)
{
    __shared__ unsigned int s_ladrilho;
    __shared__ MbSomaBloco s_soma;
    if (!mb_sm_permitido()) {  /* --sms: este SM nao participa */
        if (PERFIL) mb_perfil_inativo(perfil);
        return;
    }
    unsigned long long inicio_ns = 0ull, trabalho = 0ull;
    long long inicio_ciclos = 0;
    unsigned int pixels = 0u;
    if (PERFIL) mb_perfil_comecar(&s_soma, &inicio_ns, &inicio_ciclos);

    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int ladrilhos =
        c_param.ladrilhos_x * (unsigned int)((linhas - 1) / (int)blockDim.y + 1);
    for (;;) {
        if (tid == 0u) s_ladrilho = atomicAdd(&contadores->fila, 1u);
        __syncthreads();
        const unsigned int t = s_ladrilho;  /* igual para o bloco inteiro */
        if (t >= ladrilhos) break;
        const unsigned int x = (t % c_param.ladrilhos_x) * blockDim.x + threadIdx.x;
        const unsigned int ly = (t / c_param.ladrilhos_x) * blockDim.y + threadIdx.y;
        if (x < (unsigned)c_param.width && ly < (unsigned)linhas) {
            const int y = linha0 + (int)ly;
            const double cr = mb_coordenada(c_param.real_a, c_param.real_b, c_param.passo_real, (int)x, c_param.width);
            const double ci = mb_coordenada(c_param.imag_a, c_param.imag_b, c_param.passo_imag, y, c_param.height);
            const int contagem = mb_escape(cr, ci, c_param.max_iter);
            contagens[(size_t)y * (size_t)c_param.width + (size_t)x] = (int32_t)contagem;
            trabalho += (unsigned long long)mb_iteracoes_executadas(contagem, c_param.max_iter);
            ++pixels;
        }
        __syncthreads();  /* todos leram s_ladrilho antes da proxima busca */
    }
    if (PERFIL) mb_perfil_terminar(&s_soma, inicio_ns, inicio_ciclos, trabalho, pixels, perfil);
}

/* Maior valor entre as 32 lanes, devolvido a todas. */
__device__ __forceinline__ unsigned int mb_maximo_warp(unsigned int v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(MB_MASCARA_CHEIA, v);  /* 1 instrucao (sm_80+) */
#else
    for (int d = MB_WARP / 2; d > 0; d /= 2) {
        const unsigned int outro = __shfl_xor_sync(MB_MASCARA_CHEIA, v, d);
        v = outro > v ? outro : v;
    }
    return v;
#endif
}

/* Realocacao de pixels por lane (mitigacao da divergencia de warps).
   No kernel pixel o warp executa ate a lane mais lenta escapar e as lanes
   que ja terminaram ficam ociosas. Aqui cada thread itera no maximo
   c_param.rodada vezes; entao o warp vota quais lanes estao livres e o
   lider pede, com UM atomicAdd, um pixel novo para cada uma (os indices
   sao repartidos por __popc). Assim uma lane ociosa espera no maximo uma
   rodada. Exige blocos com multiplo de 32 threads: todo voto/troca usa as
   32 lanes, e o laco externo e uniforme no warp (as saidas dependem so de
   valores iguais em todas as lanes). */
template <bool PERFIL, bool MEDIR_PASSOS = PERFIL>
__global__ void mb_kernel_realocacao(int32_t *__restrict__ contagens, int linha0, int linhas,
                                     MbContadores *__restrict__ contadores,
                                     MbRegistroBloco *__restrict__ perfil)
{
    __shared__ MbSomaBloco s_soma;
    if (!mb_sm_permitido()) {  /* --sms: este SM nao participa */
        if (PERFIL) mb_perfil_inativo(perfil);
        return;
    }
    unsigned long long inicio_ns = 0ull, trabalho = 0ull;
    long long inicio_ciclos = 0;
    unsigned int pixels = 0u;
    if (PERFIL) mb_perfil_comecar(&s_soma, &inicio_ns, &inicio_ciclos);

    const unsigned int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const unsigned int lane = tid % MB_WARP;
    const unsigned int anteriores = (1u << lane) - 1u;  /* lanes de indice menor */
    const unsigned int largura = (unsigned int)c_param.width;
    const unsigned int total = (unsigned int)linhas * largura;      /* pixels da faixa */
    const size_t inicio_faixa = (size_t)linha0 * (size_t)largura;  /* 1o pixel da faixa */
    const int max_iter = c_param.max_iter;
    const int rodada = c_param.rodada;
    MbOrbita o = {0.0, 0.0, 0.0, 0.0, 0};
    double cr = 0.0, ci = 0.0;
    unsigned int pixel = 0u;  /* indice dentro da faixa */
    int ativo = 0, fila_vazia = 0;
    unsigned long long passos = 0ull;  /* igual em todas as lanes */

    for (;;) {
        /* 1) Realocacao: pixels novos para as lanes livres. */
        const unsigned int livres = __ballot_sync(MB_MASCARA_CHEIA, !ativo);
        if (livres != 0u) {
            if (fila_vazia) {
                if (livres == MB_MASCARA_CHEIA) break;  /* nada mais a fazer */
            } else {
                const int lider = __ffs((int)livres) - 1;
                const unsigned int pedidos = (unsigned int)__popc(livres);
                unsigned int base = 0u;
                if ((int)lane == lider) base = atomicAdd(&contadores->fila, pedidos);
                base = __shfl_sync(MB_MASCARA_CHEIA, base, lider);
                if (base + pedidos >= total) fila_vazia = 1;
                if (!ativo) {
                    const unsigned int p = base + (unsigned int)__popc(livres & anteriores);
                    if (p < total) {
                        pixel = p;
                        cr = mb_coordenada(c_param.real_a, c_param.real_b, c_param.passo_real,
                                           (int)(p % largura), c_param.width);
                        ci = mb_coordenada(c_param.imag_a, c_param.imag_b, c_param.passo_imag,
                                           linha0 + (int)(p / largura), c_param.height);
                        o.zr = o.zi = o.zr2 = o.zi2 = 0.0;
                        o.i = 0;
                        ativo = 1;
                    }
                }
                if (livres == MB_MASCARA_CHEIA && base >= total) break;  /* fila ja vazia */
            }
        }

        /* 2) Ate 'rodada' iteracoes do pixel atual (mesma contagem de mb_escape). */
        int executadas = 0;
        if (ativo) {
            int contagem = -1;
            while (executadas < rodada) {
                ++executadas;
                if (mb_iterar(cr, ci, &o)) {
                    contagem = o.i;
                    break;
                }
                if (o.i == max_iter) {
                    contagem = max_iter;
                    break;
                }
            }
            if (contagem >= 0) {
                contagens[inicio_faixa + pixel] = (int32_t)contagem;
                trabalho += (unsigned long long)mb_iteracoes_executadas(contagem, c_param.max_iter);
                ++pixels;
                ativo = 0;
            }
        }
        /* O warp ocupou a rodada pelo tempo da lane que mais iterou. */
        if (MEDIR_PASSOS) passos += mb_maximo_warp((unsigned int)executadas);
    }
    if (MEDIR_PASSOS && lane == 0u) atomicAdd(&contadores->passos_warp, passos);
    if (PERFIL) mb_perfil_terminar(&s_soma, inicio_ns, inicio_ciclos, trabalho, pixels, perfil);
}

/* --sms: descobre os ids de SM. A grade enche a GPU e cada bloco fica
   residente ~200 us, entao todos os SMs recebem blocos ao mesmo tempo. O
   limite em ciclos so garante a saida se o %globaltimer nao avancar. */
__global__ void mb_kernel_sondar_sms(unsigned int *__restrict__ smids)
{
    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const unsigned long long inicio = mb_relogio_global();
        const long long ciclos0 = clock64();
        while (mb_relogio_global() - inicio < MB_SONDA_NS &&
               clock64() - ciclos0 < MB_SONDA_CICLOS_MAX) {
        }
        smids[blockIdx.x] = mb_smid();
    }
}

/* ===== Configuracao e argumentos ===== */

static void mb_definir_regiao(MbConfig *cfg)
{
    if (cfg->caso == MB_ZOOM) {
        /* Literais da Etapa 1: evita alterar o dominio por arredondamento. */
        cfg->real_a = -0.743643887 - 0.0015; /* mesmo calculo da referencia Python */
        cfg->real_b = -0.742143887;
        cfg->imag_a = 0.130325904;
        cfg->imag_b = 0.133325904;
        if (cfg->height != cfg->width) {
            double meia_altura = 0.0015 * (double)cfg->height / cfg->width;
            cfg->imag_a = 0.131825904 - meia_altura;
            cfg->imag_b = 0.131825904 + meia_altura;
        }
    } else {
        cfg->real_a = -2.0;
        cfg->real_b = 1.0;
        cfg->imag_a = -1.5;
        cfg->imag_b = 1.5;
    }
}

static void mb_config_padrao(MbConfig *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->width = cfg->height = 4096;
    cfg->max_iter = 1000;
    cfg->caso = MB_PADRAO;
    cfg->kernel = MB_KERNEL_PIXEL;
    cfg->bloco_x = 16;
    cfg->bloco_y = 16;
    cfg->repeticoes = 5;
    cfg->aquecimento = 1;
    cfg->dispositivo = 0;
    cfg->memoria_host = MB_HOST_PINNED;
    cfg->rodada = MB_RODADA_PADRAO;
    cfg->blocos_persistentes = 0;
    cfg->faixas = 1;
    cfg->sms = 0;
    cfg->perfil = 0;
    cfg->sem_sobreposicao = 0;
    snprintf(cfg->saida, sizeof(cfg->saida), "%s", "mandelbrot_cuda");
    mb_definir_regiao(cfg);
}

static const char *mb_nome_caso(int caso)
{
    return caso == MB_ZOOM ? "zoom" : "padrao";
}

static const char *mb_nome_kernel(int kernel)
{
    switch (kernel) {
    case MB_KERNEL_PIXEL: return "pixel";
    case MB_KERNEL_DINAMICO: return "dinamico";
    case MB_KERNEL_REALOCACAO: return "realocacao";
    default: return "desconhecido";
    }
}

static int mb_kernel_persistente(int kernel)
{
    return kernel == MB_KERNEL_DINAMICO || kernel == MB_KERNEL_REALOCACAO;
}

static const char *mb_nome_memoria(int memoria)
{
    return memoria == MB_HOST_PAGINAVEL ? "paginavel" : "pinned";
}

static int mb_total_pixels(const MbConfig *cfg, size_t *total)
{
    size_t n;
    if (cfg->width < 2 || cfg->height < 2) return 0;
    if ((size_t)cfg->height > SIZE_MAX / (size_t)cfg->width) return 0;
    n = (size_t)cfg->width * (size_t)cfg->height;
    if (n > SIZE_MAX / sizeof(int32_t)) return 0;
    *total = n;
    return 1;
}

static int mb_ler_inteiro(const char *texto, int minimo, int *valor)
{
    char *fim;
    long numero;
    errno = 0;
    numero = strtol(texto, &fim, 10);
    if (errno || fim == texto || *fim != '\0' || numero < minimo || numero > INT_MAX)
        return 0;
    *valor = (int)numero;
    return 1;
}

/* Formato BXxBY, ex.: 16x16, 32x8. Limite de 1024 threads por bloco. */
static int mb_ler_bloco(const char *texto, int *bx, int *by)
{
    char *fim;
    long x, y;
    errno = 0;
    x = strtol(texto, &fim, 10);
    if (errno || fim == texto || (*fim != 'x' && *fim != 'X')) return 0;
    texto = fim + 1;
    y = strtol(texto, &fim, 10);
    if (errno || fim == texto || *fim != '\0') return 0;
    if (x < 1 || y < 1 || x > 1024 || y > 1024 || x * y > 1024) return 0;
    *bx = (int)x;
    *by = (int)y;
    return 1;
}

static int mb_copiar_caminho(char *destino, size_t capacidade, const char *valor)
{
    if (!*valor || strlen(valor) >= capacidade) return 0;
    memcpy(destino, valor, strlen(valor) + 1);
    return 1;
}

static void mb_ajuda(FILE *destino, const char *programa)
{
    fprintf(destino,
            "Uso: %s [--caso padrao|zoom] [--width N] [--height N] [--max-iter N]\n"
            "          [--saida PREFIXO] [--ppm]\n"
            "CUDA:     [--kernel pixel|dinamico|realocacao] [--bloco BXxBY]\n"
            "          [--repeticoes N] [--aquecimento N] [--dispositivo N]\n"
            "          [--memoria-host pinned|paginavel]\n"
            "          [--faixas N]  kernel e copia D2H por faixas de linhas, com\n"
            "          sobreposicao (host pinned); use se o Windows abortar o\n"
            "          kernel por tempo (TDR). Maximo %d.\n"
            "          [--sem-sobreposicao]  controle: copias so apos o ultimo kernel\n"
            "Persistentes (dinamico, realocacao):\n"
            "          [--blocos-persistentes N]  (padrao: blocos ativos/SM x SMs)\n"
            "          [--rodada N]  iteracoes entre realocacoes (padrao %d)\n"
            "          [--sms K]  usar so K SMs (escalabilidade forte)\n"
            "          O kernel realocacao exige BX*BY multiplo de 32.\n"
            "Perfil:   [--perfil]  execucao extra instrumentada: tempo e trabalho\n"
            "          por bloco e por SM, FBC (PREFIXO_blocos.csv, PREFIXO_sms.csv)\n"
            "Validacao:[--referencia ARQUIVO.bin]  (matriz int32 do sequencial)\n"
            "Padrao: 4096x4096, 1000 iteracoes (zoom: 5000), kernel pixel, bloco\n"
            "        16x16, 5 repeticoes medidas apos 1 aquecimento, host pinned.\n"
            "Grava PREFIXO.bin, PREFIXO_metricas.csv, PREFIXO_reps.csv e\n"
            "PREFIXO_ambiente.txt; --ppm acrescenta uma imagem P3.\n"
            "A pasta de destino deve existir; os arquivos do prefixo sao substituidos.\n"
            "Codigo de saida %d: matriz fora do criterio da secao 5.5 (--referencia).\n",
            programa, MB_FAIXAS_MAX, MB_RODADA_PADRAO, MB_SAIDA_CORRETUDE_FALHOU);
}

/* Retorna 0 em sucesso, 1 para --help e -1 para argumentos invalidos. */
static int mb_ler_argumentos(int argc, char **argv, MbConfig *cfg,
                             char *erro, size_t erro_cap)
{
    static const char *const com_valor[] = {
        "--caso", "--width", "--height", "--max-iter", "--saida", "--kernel",
        "--bloco", "--repeticoes", "--aquecimento", "--dispositivo",
        "--memoria-host", "--referencia", "--rodada", "--blocos-persistentes",
        "--faixas", "--sms", NULL
    };
    int max_iter_informado = 0;
    size_t total;
    for (int i = 1; i < argc; ++i) {
        const char *opcao = argv[i];
        const char *valor;
        int conhecida = 0;
        if (strcmp(opcao, "--help") == 0 || strcmp(opcao, "-h") == 0) return 1;
        if (strcmp(opcao, "--ppm") == 0) {
            cfg->ppm = 1;
            continue;
        }
        if (strcmp(opcao, "--perfil") == 0) {
            cfg->perfil = 1;
            continue;
        }
        if (strcmp(opcao, "--sem-sobreposicao") == 0) {
            cfg->sem_sobreposicao = 1;
            continue;
        }
        for (int k = 0; com_valor[k]; ++k)
            if (strcmp(opcao, com_valor[k]) == 0) conhecida = 1;
        if (!conhecida) {
            snprintf(erro, erro_cap, "Opcao desconhecida: %s", opcao);
            return -1;
        }
        if (++i >= argc) {
            snprintf(erro, erro_cap, "Falta o valor de %s", opcao);
            return -1;
        }
        valor = argv[i];
        if (strcmp(opcao, "--caso") == 0) {
            if (strcmp(valor, "padrao") == 0) cfg->caso = MB_PADRAO;
            else if (strcmp(valor, "zoom") == 0) cfg->caso = MB_ZOOM;
            else {
                snprintf(erro, erro_cap, "Caso deve ser padrao ou zoom.");
                return -1;
            }
        } else if (strcmp(opcao, "--kernel") == 0) {
            if (strcmp(valor, "pixel") == 0) {
                cfg->kernel = MB_KERNEL_PIXEL;
            } else if (strcmp(valor, "dinamico") == 0) {
                cfg->kernel = MB_KERNEL_DINAMICO;
            } else if (strcmp(valor, "realocacao") == 0) {
                cfg->kernel = MB_KERNEL_REALOCACAO;
            } else {
                snprintf(erro, erro_cap, "Kernel desconhecido: %s", valor);
                return -1;
            }
        } else if (strcmp(opcao, "--bloco") == 0) {
            if (!mb_ler_bloco(valor, &cfg->bloco_x, &cfg->bloco_y)) {
                snprintf(erro, erro_cap,
                         "Bloco invalido: %s (use BXxBY, ex.: 16x16, com BX*BY <= 1024).", valor);
                return -1;
            }
        } else if (strcmp(opcao, "--memoria-host") == 0) {
            if (strcmp(valor, "pinned") == 0) cfg->memoria_host = MB_HOST_PINNED;
            else if (strcmp(valor, "paginavel") == 0) cfg->memoria_host = MB_HOST_PAGINAVEL;
            else {
                snprintf(erro, erro_cap, "Memoria do host deve ser pinned ou paginavel.");
                return -1;
            }
        } else if (strcmp(opcao, "--saida") == 0) {
            if (!mb_copiar_caminho(cfg->saida, sizeof(cfg->saida), valor)) {
                snprintf(erro, erro_cap, "Prefixo de saida vazio ou muito longo.");
                return -1;
            }
        } else if (strcmp(opcao, "--referencia") == 0) {
            if (!mb_copiar_caminho(cfg->referencia, sizeof(cfg->referencia), valor)) {
                snprintf(erro, erro_cap, "Caminho de referencia vazio ou muito longo.");
                return -1;
            }
        } else {
            int numero;
            int minimo = 1;
            if (strcmp(opcao, "--width") == 0 || strcmp(opcao, "--height") == 0) minimo = 2;
            if (strcmp(opcao, "--aquecimento") == 0 || strcmp(opcao, "--dispositivo") == 0)
                minimo = 0;
            if (!mb_ler_inteiro(valor, minimo, &numero)) {
                snprintf(erro, erro_cap, "Valor invalido para %s: %s", opcao, valor);
                return -1;
            }
            if (strcmp(opcao, "--width") == 0) cfg->width = numero;
            else if (strcmp(opcao, "--height") == 0) cfg->height = numero;
            else if (strcmp(opcao, "--repeticoes") == 0) cfg->repeticoes = numero;
            else if (strcmp(opcao, "--aquecimento") == 0) cfg->aquecimento = numero;
            else if (strcmp(opcao, "--dispositivo") == 0) cfg->dispositivo = numero;
            else if (strcmp(opcao, "--rodada") == 0) cfg->rodada = numero;
            else if (strcmp(opcao, "--blocos-persistentes") == 0) cfg->blocos_persistentes = numero;
            else if (strcmp(opcao, "--faixas") == 0) cfg->faixas = numero;
            else if (strcmp(opcao, "--sms") == 0) cfg->sms = numero;
            else {
                cfg->max_iter = numero;
                max_iter_informado = 1;
            }
        }
    }
    if (!max_iter_informado) cfg->max_iter = cfg->caso == MB_ZOOM ? 5000 : 1000;
    if (cfg->repeticoes > MB_REPETICOES_MAX || cfg->aquecimento > MB_REPETICOES_MAX) {
        snprintf(erro, erro_cap, "Repeticoes e aquecimento limitados a %d.", MB_REPETICOES_MAX);
        return -1;
    }
    if (cfg->kernel == MB_KERNEL_REALOCACAO && (cfg->bloco_x * cfg->bloco_y) % MB_WARP != 0) {
        snprintf(erro, erro_cap,
                 "O kernel realocacao exige BX*BY multiplo de %d (warps completos).", MB_WARP);
        return -1;
    }
    if (cfg->faixas > MB_FAIXAS_MAX) {
        snprintf(erro, erro_cap, "--faixas limitado a %d.", MB_FAIXAS_MAX);
        return -1;
    }
    if (cfg->sms > 0 && !mb_kernel_persistente(cfg->kernel)) {
        snprintf(erro, erro_cap, "--sms exige um kernel persistente (dinamico ou realocacao).");
        return -1;
    }
    if (cfg->sms > 0 && cfg->blocos_persistentes > 0) {
        snprintf(erro, erro_cap, "--sms usa a grade de ocupacao maxima; nao combine com "
                                 "--blocos-persistentes.");
        return -1;
    }
    if (!mb_total_pixels(cfg, &total) || total > UINT64_MAX / (unsigned)cfg->max_iter) {
        snprintf(erro, erro_cap, "Dimensoes invalidas: minimo 2x2 e tamanho representavel.");
        return -1;
    }
    mb_definir_regiao(cfg);
    return 0;
}

/* ===== Utilitarios do host ===== */

static double mb_agora(void)
{
#ifdef _WIN32
    LARGE_INTEGER contador, frequencia;
    if (!QueryPerformanceFrequency(&frequencia) || !QueryPerformanceCounter(&contador)) {
        fprintf(stderr, "Falha no relogio de alta resolucao.\n");
        exit(EXIT_FAILURE);
    }
    return (double)contador.QuadPart / (double)frequencia.QuadPart;
#else
    struct timespec agora;
    if (clock_gettime(CLOCK_MONOTONIC, &agora) != 0) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return (double)agora.tv_sec + (double)agora.tv_nsec * 1e-9;
#endif
}

static uint64_t mb_hash(const int32_t *v, size_t n)
{
    uint64_t h = 14695981039346656037ULL;  /* FNV-1a 64 bits */
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint64_t)(uint32_t)v[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t mb_trabalho_total(const int32_t *v, size_t n, int max_iter)
{
    uint64_t soma = 0;
    for (size_t i = 0; i < n; ++i) soma += (uint64_t)mb_iteracoes_executadas(v[i], max_iter);
    return soma;
}

/* Passos de warp dos kernels pixel e dinamico, em que cada warp tem pixels
   fixos: a lane l do warp w do bloco (ou ladrilho) e a thread de indice
   linear t = 32w + l, que cuida do pixel (bx*BX + t%BX, by*BY + t/BX). O warp
   repete o laco de escape ate a sua maior contagem; lanes fora da imagem
   ficam ociosas o tempo todo. */
static uint64_t mb_passos_warp_estaticos(const MbConfig *cfg, const int32_t *contagens)
{
    const int bx = cfg->bloco_x, by = cfg->bloco_y, threads = bx * by;
    const int blocos_x = (cfg->width - 1) / bx + 1;
    const int blocos_y = (cfg->height - 1) / by + 1;
    uint64_t soma = 0;
    for (int bly = 0; bly < blocos_y; ++bly) {
        for (int blx = 0; blx < blocos_x; ++blx) {
            for (int inicio = 0; inicio < threads; inicio += MB_WARP) {
                const int fim = inicio + MB_WARP < threads ? inicio + MB_WARP : threads;
                int32_t maior = 0;
                for (int t = inicio; t < fim; ++t) {
                    const size_t x = (size_t)blx * bx + t % bx;
                    const size_t y = (size_t)bly * by + t / bx;
                    if (x < (size_t)cfg->width && y < (size_t)cfg->height) {
                        const int c = mb_iteracoes_executadas(
                            contagens[(size_t)y * (size_t)cfg->width + (size_t)x], cfg->max_iter);
                        if (c > maior) maior = c;
                    }
                }
                soma += (uint64_t)maior;
            }
        }
    }
    return soma;
}

static double mb_eficiencia_simt(uint64_t trabalho, double passos_warp)
{
    return passos_warp > 0.0 ? (double)trabalho / ((double)MB_WARP * passos_warp) : 0.0;
}

static double mb_campo_tempo(const MbTempos *t, int campo)
{
    switch (campo) {
    case MB_T_H2D: return t->h2d;
    case MB_T_KERNEL: return t->kernel;
    case MB_T_D2H: return t->d2h;
    case MB_T_TOTAL: return t->total;
    case MB_T_PASSOS: return (double)t->passos_warp;  /* exato ate 2^53 */
    /* Residuo da soma das etapas menos o intervalo total. A sobreposicao
       aumenta o residuo; lacunas e o reset das filas o diminuem. */
    case MB_T_SOBREPOSTO: return t->h2d + t->kernel + t->d2h - t->total;
    default: return t->total_host;
    }
}

static int mb_comparar_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* aux precisa ter n posicoes. */
static double mb_mediana(const MbTempos *t, int n, int campo, double *aux)
{
    for (int i = 0; i < n; ++i) aux[i] = mb_campo_tempo(&t[i], campo);
    qsort(aux, (size_t)n, sizeof(*aux), mb_comparar_double);
    return n % 2 ? aux[n / 2] : 0.5 * (aux[n / 2 - 1] + aux[n / 2]);
}

static double mb_minimo(const MbTempos *t, int n, int campo)
{
    double minimo = mb_campo_tempo(&t[0], campo);
    for (int i = 1; i < n; ++i)
        if (mb_campo_tempo(&t[i], campo) < minimo) minimo = mb_campo_tempo(&t[i], campo);
    return minimo;
}

static int mb_little_endian(void)
{
    uint32_t teste = 1;
    return *(const unsigned char *)&teste == 1;
}

/* ===== Consulta ao dispositivo e ao kernel compilado ===== */

static int mb_atributo(cudaDeviceAttr atributo, int dispositivo)
{
    int valor = -1;
    if (cudaDeviceGetAttribute(&valor, atributo, dispositivo) != cudaSuccess) {
        (void)cudaGetLastError();  /* nao contaminar a checagem pos-lancamento */
        return -1;
    }
    return valor;
}

static void mb_consultar_dispositivo(int dispositivo, MbDispositivo *d)
{
    memset(d, 0, sizeof(*d));
    CUDA_VERIFICAR(cudaGetDeviceProperties(&d->prop, dispositivo));
    /* Campos lidos por atributo: alguns sairam de cudaDeviceProp no CUDA 13. */
    d->clock_khz = mb_atributo(cudaDevAttrClockRate, dispositivo);
    d->clock_memoria_khz = mb_atributo(cudaDevAttrMemoryClockRate, dispositivo);
    d->barramento_bits = mb_atributo(cudaDevAttrGlobalMemoryBusWidth, dispositivo);
    d->motores_copia = mb_atributo(cudaDevAttrAsyncEngineCount, dispositivo);
    d->limite_tempo_kernel = mb_atributo(cudaDevAttrKernelExecTimeout, dispositivo);
    d->razao_fp32_fp64 = mb_atributo(cudaDevAttrSingleToDoublePrecisionPerfRatio, dispositivo);
    CUDA_VERIFICAR(cudaDriverGetVersion(&d->versao_driver));
    CUDA_VERIFICAR(cudaRuntimeGetVersion(&d->versao_runtime));
}

/* Versao medida (sem instrumentacao) de cada kernel. */
static const void *mb_funcao_kernel(int kernel)
{
    switch (kernel) {
    case MB_KERNEL_DINAMICO: return (const void *)mb_kernel_dinamico<false>;
    case MB_KERNEL_REALOCACAO: return (const void *)mb_kernel_realocacao<false>;
    default: return (const void *)mb_kernel_pixel<false>;
    }
}

static void mb_consultar_kernel(const MbConfig *cfg, const MbDispositivo *d,
                                MbKernelInfo *k)
{
    cudaFuncAttributes atributos;
    const void *funcao = mb_funcao_kernel(cfg->kernel);
    int threads = cfg->bloco_x * cfg->bloco_y;
    int warp = d->prop.warpSize > 0 ? d->prop.warpSize : 32;
    int warps_bloco = (threads + warp - 1) / warp;
    int warps_sm = d->prop.maxThreadsPerMultiProcessor / warp;
    memset(k, 0, sizeof(*k));
    CUDA_VERIFICAR(cudaFuncGetAttributes(&atributos, funcao));
    k->registradores = atributos.numRegs;
    k->memoria_local = atributos.localSizeBytes;
    k->memoria_compartilhada = atributos.sharedSizeBytes;
    k->memoria_constante = atributos.constSizeBytes;
    k->max_threads_bloco = atributos.maxThreadsPerBlock;
    k->versao_binario = atributos.binaryVersion;
    k->versao_ptx = atributos.ptxVersion;
    if (threads <= k->max_threads_bloco) {
        CUDA_VERIFICAR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &k->blocos_por_sm, funcao, threads, 0));
        if (warps_sm > 0)
            k->ocupacao_teorica = (double)(k->blocos_por_sm * warps_bloco) / warps_sm;
    }
}

static void mb_preparar_parametros(const MbConfig *cfg, MbParametros *p)
{
    memset(p, 0, sizeof(*p));
    p->real_a = cfg->real_a;
    p->imag_a = cfg->imag_a;
    /* Passos calculados no host com a mesma expressao do sequencial. */
    p->passo_real = (cfg->real_b - cfg->real_a) / (cfg->width - 1);
    p->passo_imag = (cfg->imag_b - cfg->imag_a) / (cfg->height - 1);
    p->width = cfg->width;
    p->height = cfg->height;
    p->max_iter = cfg->max_iter;
    p->real_b = cfg->real_b;
    p->imag_b = cfg->imag_b;
    p->rodada = cfg->rodada;
    p->ladrilhos_x = (unsigned int)((cfg->width - 1) / cfg->bloco_x + 1);
    /* restringir_sms e sms_permitidos: preenchidos por mb_escolher_sms(). */
}

/* ===== Faixas de linhas ===== */

/* A altura da faixa e multipla de bloco_y: os blocos de cada faixa cobrem
   os mesmos pixels que cobririam na imagem inteira, entao o mapeamento e a
   eficiencia SIMT nao mudam. Pode sobrar menos faixas que o pedido. */
static void mb_planejar_faixas(const MbConfig *cfg, MbExecucao *e)
{
    const int linhas_de_blocos = (cfg->height - 1) / cfg->bloco_y + 1;
    const int blocos_por_faixa = (linhas_de_blocos - 1) / cfg->faixas + 1;
    const int64_t linhas = (int64_t)blocos_por_faixa * cfg->bloco_y;
    e->linhas_faixa = linhas < cfg->height ? (int)linhas : cfg->height;
    e->faixas = (cfg->height - 1) / e->linhas_faixa + 1;
}

static void mb_faixa(const MbConfig *cfg, const MbExecucao *e, int faixa,
                     int *linha0, int *linhas)
{
    *linha0 = faixa * e->linhas_faixa;
    *linhas = cfg->height - *linha0 < e->linhas_faixa ? cfg->height - *linha0
                                                      : e->linhas_faixa;
}

static dim3 mb_grade_faixa(const MbConfig *cfg, const MbExecucao *e, int linhas)
{
    if (mb_kernel_persistente(cfg->kernel)) return e->grade_persistente;
    return dim3((unsigned)((cfg->width - 1) / cfg->bloco_x + 1),
                (unsigned)((linhas - 1) / cfg->bloco_y + 1), 1);
}

/* Blocos lancados somando todas as faixas (registros do --perfil). */
static size_t mb_contar_blocos(const MbConfig *cfg, const MbExecucao *e)
{
    size_t total = 0;
    for (int b = 0; b < e->faixas; ++b) {
        int linha0, linhas;
        dim3 grade;
        mb_faixa(cfg, e, b, &linha0, &linhas);
        grade = mb_grade_faixa(cfg, e, linhas);
        total += (size_t)grade.x * (size_t)grade.y;
    }
    return total;
}

/* ===== --sms: escolha dos SMs ===== */

static int mb_comparar_uint(const void *a, const void *b)
{
    unsigned int x = *(const unsigned int *)a, y = *(const unsigned int *)b;
    return (x > y) - (x < y);
}

/* Descobre os ids de SM com um kernel de sondagem e marca os K menores em
   p->sms_permitidos. 'lista' recebe os ids escolhidos (para o _ambiente). */
static int mb_escolher_sms(const MbConfig *cfg, const MbDispositivo *disp, MbParametros *p,
                           char *lista, size_t lista_cap, char *erro, size_t erro_cap)
{
    const dim3 bloco((unsigned)cfg->bloco_x, (unsigned)cfg->bloco_y, 1);
    int por_sm = 0, blocos, distintos = 0;
    unsigned int *d_ids = NULL, *ids;
    size_t usado = 0;
    dim3 grade;

    CUDA_VERIFICAR(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &por_sm, (const void *)mb_kernel_sondar_sms, cfg->bloco_x * cfg->bloco_y, 0));
    blocos = por_sm * disp->prop.multiProcessorCount;
    if (blocos < 1) {
        snprintf(erro, erro_cap, "Sondagem de SMs impossivel com bloco %dx%d.",
                 cfg->bloco_x, cfg->bloco_y);
        return 0;
    }
    ids = (unsigned int *)malloc((size_t)blocos * sizeof(*ids));
    if (!ids) {
        snprintf(erro, erro_cap, "Memoria insuficiente para a sondagem de SMs.");
        return 0;
    }
    grade = dim3((unsigned)blocos, 1, 1);
    CUDA_VERIFICAR(cudaMalloc((void **)&d_ids, (size_t)blocos * sizeof(*d_ids)));
    mb_kernel_sondar_sms<<<grade, bloco>>>(d_ids);
    CUDA_VERIFICAR(cudaGetLastError());
    CUDA_VERIFICAR(cudaMemcpy(ids, d_ids, (size_t)blocos * sizeof(*ids), cudaMemcpyDeviceToHost));
    CUDA_VERIFICAR(cudaFree(d_ids));

    qsort(ids, (size_t)blocos, sizeof(*ids), mb_comparar_uint);
    for (int i = 0; i < blocos; ++i)
        if (i == 0 || ids[i] != ids[i - 1]) ids[distintos++] = ids[i];
    if (distintos < cfg->sms) {
        snprintf(erro, erro_cap, "--sms %d, mas a sondagem encontrou %d SMs.", cfg->sms, distintos);
        free(ids);
        return 0;
    }
    lista[0] = '\0';
    for (int i = 0; i < cfg->sms; ++i) {
        if (ids[i] >= 32u * MB_SMID_PALAVRAS) {
            snprintf(erro, erro_cap, "Id de SM %u acima do suportado por --sms.", ids[i]);
            free(ids);
            return 0;
        }
        p->sms_permitidos[ids[i] / 32u] |= 1u << (ids[i] % 32u);
        if (usado < lista_cap)
            usado += (size_t)snprintf(lista + usado, lista_cap - usado, "%s%u", i ? "," : "", ids[i]);
    }
    p->restringir_sms = 1;
    free(ids);
    return 1;
}

/* ===== Pipeline (passos 2, 3 e 4), cronometrado com eventos ===== */

/* Lanca o kernel de uma faixa no stream padrao. registros != NULL escolhe a
   versao instrumentada do --perfil, que grava a partir de 'registros'. */
static void mb_lancar_kernel(const MbConfig *cfg, const MbExecucao *e, int faixa, dim3 grade,
                             int linha0, int linhas, int32_t *d_contagens,
                             MbRegistroBloco *registros, bool medir_passos)
{
    const dim3 bloco = e->bloco;
    MbContadores *contadores = e->d_contadores ? e->d_contadores + faixa : NULL;
    switch (cfg->kernel) {
    case MB_KERNEL_DINAMICO:
        if (registros)
            mb_kernel_dinamico<true><<<grade, bloco>>>(d_contagens, linha0, linhas,
                                                       contadores, registros);
        else
            mb_kernel_dinamico<false><<<grade, bloco>>>(d_contagens, linha0, linhas,
                                                        contadores, NULL);
        break;
    case MB_KERNEL_REALOCACAO:
        if (registros)
            mb_kernel_realocacao<true><<<grade, bloco>>>(d_contagens, linha0, linhas,
                                                         contadores, registros);
        else if (medir_passos)
            mb_kernel_realocacao<false, true><<<grade, bloco>>>(d_contagens, linha0, linhas,
                                                               contadores, NULL);
        else
            mb_kernel_realocacao<false><<<grade, bloco>>>(d_contagens, linha0, linhas,
                                                          contadores, NULL);
        break;
    default:
        if (registros)
            mb_kernel_pixel<true><<<grade, bloco>>>(d_contagens, linha0, linhas, registros);
        else
            mb_kernel_pixel<false><<<grade, bloco>>>(d_contagens, linha0, linhas, NULL);
        break;
    }
}

/* Os kernels das faixas rodam em sequencia no stream padrao. A copia de
   cada faixa espera so o kernel dela (evento) e vai para o stream e->copia,
   sobrepondo-se aos kernels seguintes. Todos os kernels sao enfileirados
   antes das copias: com host paginavel a copia bloqueia o host, mas os
   kernels restantes ja estao na fila da GPU. */
static void mb_executar_pipeline(const MbConfig *cfg, const MbParametros *param,
                                 const MbExecucao *e, int32_t *d_contagens,
                                 int32_t *h_contagens, bool instrumentar, bool medir_passos, MbTempos *t)
{
    float ms = 0.0f;
    double inicio_host = mb_agora();
    size_t registro = 0;
    MbContadores lidos[MB_FAIXAS_MAX];

    /* A fila e estado interno da GPU. O reset entra no total, mas nao no H2D. */
    CUDA_VERIFICAR(cudaEventRecord(e->inicio, 0));
    CUDA_VERIFICAR(cudaMemcpyToSymbol(c_param, param, sizeof(*param)));
    CUDA_VERIFICAR(cudaEventRecord(e->h2d, 0));
    if (e->d_contadores)
        CUDA_VERIFICAR(cudaMemsetAsync(e->d_contadores, 0,
                                       (size_t)e->faixas * sizeof(MbContadores), 0));

    /* Passo 3: kernels (lancamento assincrono; erro de configuracao aparece
       em cudaGetLastError, erro de execucao na sincronizacao do evento). */
    for (int b = 0; b < e->faixas; ++b) {
        int linha0, linhas;
        dim3 grade;
        mb_faixa(cfg, e, b, &linha0, &linhas);
        grade = mb_grade_faixa(cfg, e, linhas);
        CUDA_VERIFICAR(cudaEventRecord(e->kernel_ini[b], 0));
        mb_lancar_kernel(cfg, e, b, grade, linha0, linhas, d_contagens,
                         instrumentar ? e->d_perfil + registro : NULL, medir_passos);
        CUDA_VERIFICAR(cudaGetLastError());
        CUDA_VERIFICAR(cudaEventRecord(e->kernel_fim[b], 0));
        registro += (size_t)grade.x * (size_t)grade.y;
    }

    /* Passo 4: cada faixa volta ao host assim que o seu kernel termina. */
    for (int b = 0; b < e->faixas; ++b) {
        int linha0, linhas;
        size_t inicio, n;
        mb_faixa(cfg, e, b, &linha0, &linhas);
        inicio = (size_t)linha0 * (size_t)cfg->width;
        n = (size_t)linhas * (size_t)cfg->width;
        /* --sem-sobreposicao: todas as copias esperam o ultimo kernel, com as
           mesmas faixas, para isolar o ganho da sobreposicao. */
        CUDA_VERIFICAR(cudaStreamWaitEvent(
            e->copia, e->kernel_fim[cfg->sem_sobreposicao ? e->faixas - 1 : b], 0));
        CUDA_VERIFICAR(cudaEventRecord(e->copia_ini[b], e->copia));
        CUDA_VERIFICAR(cudaMemcpyAsync(h_contagens + inicio, d_contagens + inicio,
                                       n * sizeof(int32_t), cudaMemcpyDeviceToHost, e->copia));
        CUDA_VERIFICAR(cudaEventRecord(e->copia_fim[b], e->copia));
    }
    CUDA_VERIFICAR(cudaEventSynchronize(e->copia_fim[e->faixas - 1]));
    t->total_host = mb_agora() - inicio_host;

    CUDA_VERIFICAR(cudaEventElapsedTime(&ms, e->inicio, e->h2d));
    t->h2d = ms * 1e-3;
    t->kernel = 0.0;
    t->d2h = 0.0;
    for (int b = 0; b < e->faixas; ++b) {
        CUDA_VERIFICAR(cudaEventElapsedTime(&ms, e->kernel_ini[b], e->kernel_fim[b]));
        t->kernel += ms * 1e-3;
        CUDA_VERIFICAR(cudaEventElapsedTime(&ms, e->copia_ini[b], e->copia_fim[b]));
        t->d2h += ms * 1e-3;
    }
    CUDA_VERIFICAR(cudaEventElapsedTime(&ms, e->inicio, e->copia_fim[e->faixas - 1]));
    t->total = ms * 1e-3;

    /* Metrica de divergencia, lida fora do intervalo cronometrado. Nos
       kernels de pixels fixos ela e calculada depois, no host. */
    t->passos_warp = 0;
    if (medir_passos || cfg->sms > 0) {
        CUDA_VERIFICAR(cudaMemcpy(lidos, e->d_contadores, (size_t)e->faixas * sizeof(MbContadores),
                                  cudaMemcpyDeviceToHost));
        for (int b = 0; b < e->faixas; ++b) {
            if (cfg->sms > 0) {
                int linha0, linhas;
                mb_faixa(cfg, e, b, &linha0, &linhas);
                const uint64_t esperado = cfg->kernel == MB_KERNEL_DINAMICO
                    ? (uint64_t)param->ladrilhos_x * ((linhas - 1) / cfg->bloco_y + 1)
                    : (uint64_t)linhas * cfg->width;
                if (lidos[b].fila < esperado) {
                    fprintf(stderr, "A fila da faixa %d nao foi consumida com --sms.\n", b);
                    exit(EXIT_FAILURE);
                }
            }
            t->passos_warp += (uint64_t)lidos[b].passos_warp;
        }
    }
}

/* ===== --perfil: agregacao por SM e FBC ===== */

static double mb_fbc(double maximo, double minimo)
{
    return maximo > 0.0 ? (maximo - minimo) / maximo : 0.0;
}

/* Agrega os blocos ativos por SM (vetor indexado por %smid, *num_sms
   posicoes) e calcula os FBCs. *base_ns = inicio do primeiro bloco ativo. */
static int mb_resumir_perfil(const MbRegistroBloco *r, size_t n, MbSmPerfil **sms_saida,
                             unsigned int *num_sms, unsigned long long *base_ns,
                             MbResumoPerfil *p)
{
    unsigned int maior_sm = 0;
    unsigned long long base = ULLONG_MAX;
    double bloco_max = 0.0, bloco_min = 0.0, t_max = 0.0, t_min = 0.0, w_max = 0.0, w_min = 0.0;
    int primeiro_bloco = 1, primeiro_sm = 1;
    MbSmPerfil *sms;

    for (size_t i = 0; i < n; ++i) {
        if (r[i].sm > maior_sm) maior_sm = r[i].sm;
        if (r[i].ativo && r[i].inicio_ns < base) base = r[i].inicio_ns;
    }
    sms = (MbSmPerfil *)calloc((size_t)maior_sm + 1, sizeof(*sms));
    if (!sms) return 0;
    for (size_t i = 0; i < n; ++i) {
        MbSmPerfil *s;
        double duracao;
        if (!r[i].ativo) continue;
        s = &sms[r[i].sm];
        if (s->blocos == 0 || r[i].inicio_ns < s->inicio_ns) s->inicio_ns = r[i].inicio_ns;
        if (s->blocos == 0 || r[i].fim_ns > s->fim_ns) s->fim_ns = r[i].fim_ns;
        ++s->blocos;
        s->pixels += r[i].pixels;
        s->trabalho += r[i].trabalho;
        duracao = (double)(r[i].fim_ns - r[i].inicio_ns) * 1e-9;
        if (primeiro_bloco || duracao > bloco_max) bloco_max = duracao;
        if (primeiro_bloco || duracao < bloco_min) bloco_min = duracao;
        primeiro_bloco = 0;
    }
    p->sms_usados = 0;
    for (unsigned int i = 0; i <= maior_sm; ++i) {
        double tempo, trabalho;
        if (sms[i].blocos == 0) continue;
        tempo = (double)(sms[i].fim_ns - sms[i].inicio_ns) * 1e-9;
        trabalho = (double)sms[i].trabalho;
        if (primeiro_sm || tempo > t_max) t_max = tempo;
        if (primeiro_sm || tempo < t_min) t_min = tempo;
        if (primeiro_sm || trabalho > w_max) w_max = trabalho;
        if (primeiro_sm || trabalho < w_min) w_min = trabalho;
        primeiro_sm = 0;
        ++p->sms_usados;
    }
    p->executado = 1;
    p->tempo_sm_max = t_max;
    p->tempo_sm_min = t_min;
    p->fbc_sm_tempo = mb_fbc(t_max, t_min);
    p->fbc_sm_trabalho = mb_fbc(w_max, w_min);
    p->fbc_bloco_tempo = mb_fbc(bloco_max, bloco_min);
    *sms_saida = sms;
    *num_sms = maior_sm + 1;
    *base_ns = base == ULLONG_MAX ? 0ull : base;
    return 1;
}

static FILE *mb_fopen(const char *caminho, const char *modo)
{
#ifdef _WIN32
    wchar_t destino[MB_CAMINHO_MAX + 64];
    wchar_t tipo[8];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, caminho, -1,
                             destino, MB_CAMINHO_MAX + 64) ||
        !MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, modo, -1, tipo, 8)) {
        errno = EINVAL;
        return NULL;
    }
    return _wfopen(destino, tipo);
#else
    return fopen(caminho, modo);
#endif
}

/* ===== Corretude: comparacao com a matriz do sequencial (secao 5.5) ===== */

static int mb_comparar_referencia(const MbConfig *cfg, const int32_t *imagem,
                                  size_t total, MbComparacao *c,
                                  char *erro, size_t erro_cap)
{
    const size_t bloco = (size_t)1 << 20;
    FILE *arquivo;
    int32_t *buffer;
    size_t lidos = 0;
    int ok = 1, inverter = !mb_little_endian();

    memset(c, 0, sizeof(*c));
    arquivo = mb_fopen(cfg->referencia, "rb");
    if (!arquivo) {
        snprintf(erro, erro_cap, "Nao foi possivel abrir a referencia %s: %s",
                 cfg->referencia, strerror(errno));
        return 0;
    }
    buffer = (int32_t *)malloc(bloco * sizeof(int32_t));
    if (!buffer) {
        fclose(arquivo);
        snprintf(erro, erro_cap, "Memoria insuficiente para comparar a referencia.");
        return 0;
    }
    while (ok && lidos < total) {
        size_t quer = total - lidos < bloco ? total - lidos : bloco;
        size_t n = fread(buffer, sizeof(int32_t), quer, arquivo);
        if (n != quer) {
            snprintf(erro, erro_cap, "Referencia menor que %dx%d int32.", cfg->width, cfg->height);
            ok = 0;
            break;
        }
        for (size_t i = 0; i < n; ++i) {
            uint32_t bruto = (uint32_t)buffer[i];
            int64_t esperado, diferenca;
            if (inverter)  /* arquivo e sempre little-endian */
                bruto = (bruto >> 24) | ((bruto >> 8) & 0xFF00u) |
                        ((bruto << 8) & 0xFF0000u) | (bruto << 24);
            esperado = (int64_t)(int32_t)bruto;
            diferenca = (int64_t)imagem[lidos + i] - esperado;
            if (diferenca < 0) diferenca = -diferenca;
            if (diferenca) {
                ++c->divergentes;
                if (diferenca == 1) ++c->diferenca_um;
                if (diferenca > c->diferenca_maxima) c->diferenca_maxima = diferenca;
            }
        }
        lidos += n;
    }
    if (ok && (fgetc(arquivo) != EOF || ferror(arquivo))) {
        snprintf(erro, erro_cap, "Referencia de tamanho incorreto ou ilegivel (%dx%d).",
                 cfg->width, cfg->height);
        ok = 0;
    }
    free(buffer);
    if (fclose(arquivo) != 0 && ok) {
        snprintf(erro, erro_cap, "Nao foi possivel fechar a referencia.");
        ok = 0;
    }
    if (!ok) return 0;
    c->executada = 1;
    c->percentual = 100.0 * (double)c->divergentes / (double)total;
    c->dentro_limites = c->percentual <= MB_LIMITE_PERCENTUAL &&
                        c->diferenca_maxima <= MB_LIMITE_DIFERENCA;
    return 1;
}

/* ===== Saidas (mesmo contrato das etapas anteriores) ===== */

static FILE *mb_abrir_saida(const MbConfig *cfg, const char *sufixo,
                            const char *modo, char *erro, size_t erro_cap)
{
    char caminho[MB_CAMINHO_MAX + 64];
    FILE *arquivo;
    snprintf(caminho, sizeof(caminho), "%s%s", cfg->saida, sufixo);
    char modo_exclusivo[8];
    snprintf(modo_exclusivo, sizeof(modo_exclusivo), "%sx", modo);
    arquivo = mb_fopen(caminho, modo_exclusivo);
    if (!arquivo)
        snprintf(erro, erro_cap, "Nao foi possivel abrir %s: %s", caminho, strerror(errno));
    return arquivo;
}

static int mb_fechar_saida(FILE *arquivo, char *erro, size_t erro_cap)
{
    int falhou = ferror(arquivo);
    if (fclose(arquivo) != 0) falhou = 1;
    if (falhou) snprintf(erro, erro_cap, "Erro ao gravar/fechar arquivo de saida.");
    return !falhou;
}

static int mb_salvar_binario(const MbConfig *cfg, const int32_t *imagem, size_t total,
                             char *erro, size_t erro_cap)
{
    FILE *arquivo = mb_abrir_saida(cfg, ".bin", "wb", erro, erro_cap);
    if (!arquivo) return 0;
    /* Contrato: int32 little-endian, row-major, sem cabecalho. */
    if (mb_little_endian()) {
        if (fwrite(imagem, sizeof(int32_t), total, arquivo) != total) {
            snprintf(erro, erro_cap, "Escrita incompleta da matriz binaria.");
            fclose(arquivo);
            return 0;
        }
    } else {
        for (size_t i = 0; i < total; ++i) {
            uint32_t v = (uint32_t)imagem[i];
            unsigned char bytes[4] = {(unsigned char)v, (unsigned char)(v >> 8),
                                      (unsigned char)(v >> 16), (unsigned char)(v >> 24)};
            if (fwrite(bytes, 1, 4, arquivo) != 4) {
                snprintf(erro, erro_cap, "Escrita incompleta da matriz binaria.");
                fclose(arquivo);
                return 0;
            }
        }
    }
    return mb_fechar_saida(arquivo, erro, erro_cap);
}

static int mb_salvar_ppm(const MbConfig *cfg, const int32_t *imagem,
                         char *erro, size_t erro_cap)
{
    FILE *arquivo = mb_abrir_saida(cfg, ".ppm", "w", erro, erro_cap);
    if (!arquivo) return 0;
    fprintf(arquivo, "P3\n%d %d\n255\n", cfg->width, cfg->height);
    for (int y = 0; y < cfg->height && !ferror(arquivo); ++y) {
        for (int x = 0; x < cfg->width; ++x) {
            int32_t iter = imagem[(size_t)y * (size_t)cfg->width + (size_t)x];
            int r = 0, g = 0, b = 0;
            if (iter != cfg->max_iter) {
                double t = log(iter + 2.0) / log(cfg->max_iter + 1.0);
                r = (int)(255 * t * t);
                g = (int)(100 * t * t * t);
                b = (int)(255 * t);
            }
            fprintf(arquivo, "%d %d %d ", r, g, b);
        }
        fputc('\n', arquivo);
    }
    return mb_fechar_saida(arquivo, erro, erro_cap);
}

/* Apenas o nome do arquivo: no Windows o argv chega na codepage ANSI, e um
   caminho com acentos tornaria o CSV invalido como UTF-8. */
static const char *mb_nome_arquivo(const char *caminho)
{
    const char *nome = caminho;
    for (const char *p = caminho; *p; ++p)
        if (*p == '/' || *p == '\\') nome = p + 1;
    return nome;
}

static void mb_campo_csv(FILE *arquivo, const char *valor)
{
    fputc('"', arquivo);
    for (; *valor; ++valor) {
        if (*valor == '"') fputc('"', arquivo);
        fputc(*valor, arquivo);
    }
    fputc('"', arquivo);
}

/* --perfil: um CSV por bloco e um por SM, tempos relativos ao 1o bloco ativo. */
static int mb_salvar_perfil(const MbConfig *cfg, const MbRegistroBloco *r, size_t n,
                            const MbSmPerfil *sms, unsigned int num_sms,
                            unsigned long long base, char *erro, size_t erro_cap)
{
    FILE *arquivo = mb_abrir_saida(cfg, "_blocos.csv", "w", erro, erro_cap);
    if (!arquivo) return 0;
    fprintf(arquivo, "bloco,sm,ativo,inicio_s,fim_s,duracao_s,ciclos,pixels,trabalho\n");
    for (size_t i = 0; i < n; ++i) {
        const double inicio = (double)(long long)(r[i].inicio_ns - base) * 1e-9;
        const double fim = (double)(long long)(r[i].fim_ns - base) * 1e-9;
        fprintf(arquivo, "%" PRIu64 ",%u,%u,%.9f,%.9f,%.9f,%" PRIu64 ",%u,%" PRIu64 "\n",
                (uint64_t)i, r[i].sm, r[i].ativo, inicio, fim, fim - inicio,
                (uint64_t)r[i].ciclos, r[i].pixels, (uint64_t)r[i].trabalho);
    }
    if (!mb_fechar_saida(arquivo, erro, erro_cap)) return 0;

    arquivo = mb_abrir_saida(cfg, "_sms.csv", "w", erro, erro_cap);
    if (!arquivo) return 0;
    fprintf(arquivo, "sm,blocos,pixels,trabalho,inicio_s,fim_s,tempo_s\n");
    for (unsigned int i = 0; i < num_sms; ++i) {
        double inicio, fim;
        if (sms[i].blocos == 0) continue;
        inicio = (double)(sms[i].inicio_ns - base) * 1e-9;
        fim = (double)(sms[i].fim_ns - base) * 1e-9;
        fprintf(arquivo, "%u,%u,%" PRIu64 ",%" PRIu64 ",%.9f,%.9f,%.9f\n", i, sms[i].blocos,
                sms[i].pixels, sms[i].trabalho, inicio, fim, fim - inicio);
    }
    return mb_fechar_saida(arquivo, erro, erro_cap);
}

typedef struct {
    const MbConfig *cfg;
    const MbDispositivo *disp;
    const MbKernelInfo *kinfo;
    const MbTempos *tempos;
    const MbComparacao *comparacao;
    const MbExecucao *exe;
    const MbResumoPerfil *perfil;
    const char *sms_lista;  /* ids escolhidos por --sms ("" sem restricao) */
    dim3 grade;             /* maior grade por lancamento */
    double tempo_setup;
    double tempo_escrita;
    uint64_t trabalho;
    int deterministico;
} MbResumo;

static int mb_sms_alvo(const MbResumo *r)
{
    return r->cfg->sms > 0 ? r->cfg->sms : r->disp->prop.multiProcessorCount;
}

static int mb_salvar_metricas(const MbResumo *r, char *erro, size_t erro_cap)
{
    const MbConfig *cfg = r->cfg;
    const int n = cfg->repeticoes;
    double *aux = (double *)malloc((size_t)n * sizeof(double));
    double kernel_mediana, passos_mediana;
    FILE *arquivo;
    if (!aux) {
        snprintf(erro, erro_cap, "Memoria insuficiente para as metricas.");
        return 0;
    }
    arquivo = mb_abrir_saida(cfg, "_metricas.csv", "w", erro, erro_cap);
    if (!arquivo) {
        free(aux);
        return 0;
    }
    kernel_mediana = mb_mediana(r->tempos, n, MB_T_KERNEL, aux);
    passos_mediana = mb_mediana(r->tempos, n, MB_T_PASSOS, aux);
    fprintf(arquivo,
            "versao,kernel,aritmetica,caso,width,height,max_iter,"
            "real_a,real_b,imag_a,imag_b,bloco_x,bloco_y,threads_bloco,"
            "grade_x,grade_y,blocos_total,memoria_host,repeticoes,aquecimento,rodada_iter,"
            "faixas,sobreposicao,sms_alvo,"
            "tempo_h2d_s,tempo_kernel_s,tempo_d2h_s,tempo_total_s,tempo_total_host_s,"
            "tempo_kernel_min_s,tempo_total_min_s,tempo_setup_s,tempo_escrita_s,"
            "tempo_sobreposto_s,"
            "trabalho_total,iteracoes_por_s,deterministico,"
            "registradores_thread,memoria_local_bytes,blocos_ativos_sm,ocupacao_teorica,"
            "passos_warp,eficiencia_simt,"
            "perfil_tempo_kernel_s,sms_usados,fbc_sm_tempo,fbc_sm_trabalho,fbc_bloco_tempo,"
            "gpu,compute_capability,sms,"
            "referencia_arquivo,pixels_divergentes,percentual_divergente,"
            "diferenca_maxima,dentro_limites\n");
    fprintf(arquivo, "%s,%s,%s,%s,%d,%d,%d,%.17g,%.17g,%.17g,%.17g,%d,%d,%d,"
            "%u,%u,%" PRIu64 ",%s,%d,%d,",
            MB_VERSAO, mb_nome_kernel(cfg->kernel), MB_ARITMETICA, mb_nome_caso(cfg->caso),
            cfg->width, cfg->height, cfg->max_iter,
            cfg->real_a, cfg->real_b, cfg->imag_a, cfg->imag_b,
            cfg->bloco_x, cfg->bloco_y, cfg->bloco_x * cfg->bloco_y,
            r->grade.x, r->grade.y, (uint64_t)mb_contar_blocos(r->cfg, r->exe),
            mb_nome_memoria(cfg->memoria_host), n, cfg->aquecimento);
    if (cfg->kernel == MB_KERNEL_REALOCACAO) fprintf(arquivo, "%d,", cfg->rodada);
    else fputc(',', arquivo);
    fprintf(arquivo, "%d,%d,%d,", r->exe->faixas, !r->cfg->sem_sobreposicao, mb_sms_alvo(r));
    fprintf(arquivo, "%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,",
            mb_mediana(r->tempos, n, MB_T_H2D, aux), kernel_mediana,
            mb_mediana(r->tempos, n, MB_T_D2H, aux),
            mb_mediana(r->tempos, n, MB_T_TOTAL, aux),
            mb_mediana(r->tempos, n, MB_T_TOTAL_HOST, aux),
            mb_minimo(r->tempos, n, MB_T_KERNEL), mb_minimo(r->tempos, n, MB_T_TOTAL),
            r->tempo_setup, r->tempo_escrita, mb_mediana(r->tempos, n, MB_T_SOBREPOSTO, aux));
    fprintf(arquivo, "%" PRIu64 ",%.6e,%d,%d,%" PRIu64 ",%d,%.4f,",
            r->trabalho, kernel_mediana > 0.0 ? (double)r->trabalho / kernel_mediana : 0.0,
            r->deterministico, r->kinfo->registradores, (uint64_t)r->kinfo->memoria_local,
            r->kinfo->blocos_por_sm, r->kinfo->ocupacao_teorica);
    fprintf(arquivo, "%.17g,%.6f,", passos_mediana,  /* mediana par pode terminar em .5 */
            mb_eficiencia_simt(r->trabalho, passos_mediana));
    if (r->perfil->executado)
        fprintf(arquivo, "%.9f,%d,%.6f,%.6f,%.6f,", r->perfil->tempo_kernel,
                r->perfil->sms_usados, r->perfil->fbc_sm_tempo, r->perfil->fbc_sm_trabalho,
                r->perfil->fbc_bloco_tempo);
    else
        fprintf(arquivo, ",,,,,");
    mb_campo_csv(arquivo, r->disp->prop.name);
    fprintf(arquivo, ",%d.%d,%d,", r->disp->prop.major, r->disp->prop.minor,
            r->disp->prop.multiProcessorCount);
    if (r->comparacao->executada) {
        mb_campo_csv(arquivo, mb_nome_arquivo(cfg->referencia));
        fprintf(arquivo, ",%" PRIu64 ",%.6f,%" PRId64 ",%d\n",
                r->comparacao->divergentes, r->comparacao->percentual,
                r->comparacao->diferenca_maxima, r->comparacao->dentro_limites);
    } else {
        fprintf(arquivo, ",,,,\n");
    }
    free(aux);
    return mb_fechar_saida(arquivo, erro, erro_cap);
}

static int mb_salvar_repeticoes(const MbResumo *r, char *erro, size_t erro_cap)
{
    FILE *arquivo = mb_abrir_saida(r->cfg, "_reps.csv", "w", erro, erro_cap);
    if (!arquivo) return 0;
    fprintf(arquivo, "rep,tempo_h2d_s,tempo_kernel_s,tempo_d2h_s,tempo_total_s,"
                     "tempo_total_host_s,tempo_sobreposto_s,passos_warp,eficiencia_simt,"
                     "hash_fnv64\n");
    for (int i = 0; i < r->cfg->repeticoes; ++i) {
        const MbTempos *t = &r->tempos[i];
        fprintf(arquivo, "%d,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%" PRIu64 ",%.6f,%016" PRIx64 "\n",
                i + 1, t->h2d, t->kernel, t->d2h, t->total, t->total_host,
                mb_campo_tempo(t, MB_T_SOBREPOSTO), t->passos_warp,
                mb_eficiencia_simt(r->trabalho, (double)t->passos_warp), t->hash);
    }
    return mb_fechar_saida(arquivo, erro, erro_cap);
}

static int mb_salvar_ambiente(const MbResumo *r, char *erro, size_t erro_cap)
{
    const MbDispositivo *d = r->disp;
    const MbKernelInfo *k = r->kinfo;
    FILE *arquivo = mb_abrir_saida(r->cfg, "_ambiente.txt", "w", erro, erro_cap);
    if (!arquivo) return 0;
    fprintf(arquivo, "versao=%s\naritmetica=%s\nkernel=%s\n",
            MB_VERSAO, MB_ARITMETICA, mb_nome_kernel(r->cfg->kernel));
    fprintf(arquivo, "bloco=%dx%d\ngrade=%ux%u\n",
            r->cfg->bloco_x, r->cfg->bloco_y, r->grade.x, r->grade.y);
    if (mb_kernel_persistente(r->cfg->kernel))
        fprintf(arquivo, "blocos_persistentes=%u (%s)\n", r->grade.x,
                r->cfg->blocos_persistentes ? "--blocos-persistentes"
                                            : "blocos ativos por SM x SMs");
    if (r->cfg->kernel == MB_KERNEL_REALOCACAO)
        fprintf(arquivo, "rodada_iter=%d\n", r->cfg->rodada);
    fprintf(arquivo, "faixas=%d (pedidas %d)\nlinhas_por_faixa=%d\nsobreposicao=%s\n",
            r->exe->faixas, r->cfg->faixas, r->exe->linhas_faixa,
            r->cfg->sem_sobreposicao ? "desligada (--sem-sobreposicao)" : "ligada");
    fprintf(arquivo, "sms_alvo=%d\n", mb_sms_alvo(r));
    if (r->cfg->sms > 0) fprintf(arquivo, "sms_permitidos(%%smid)=%s\n", r->sms_lista);
    fprintf(arquivo, "gpu=%s\ncompute_capability=%d.%d\nsms=%d\n",
            d->prop.name, d->prop.major, d->prop.minor, d->prop.multiProcessorCount);
    fprintf(arquivo, "memoria_global_bytes=%" PRIu64 "\nl2_bytes=%d\n",
            (uint64_t)d->prop.totalGlobalMem, d->prop.l2CacheSize);
    fprintf(arquivo, "clock_sm_khz=%d\nclock_memoria_khz=%d\nbarramento_memoria_bits=%d\n",
            d->clock_khz, d->clock_memoria_khz, d->barramento_bits);
    fprintf(arquivo, "warp=%d\nmax_threads_por_bloco=%d\nmax_threads_por_sm=%d\n",
            d->prop.warpSize, d->prop.maxThreadsPerBlock, d->prop.maxThreadsPerMultiProcessor);
    fprintf(arquivo, "registradores_por_sm=%d\nmemoria_compartilhada_por_sm_bytes=%" PRIu64 "\n",
            d->prop.regsPerMultiprocessor, (uint64_t)d->prop.sharedMemPerMultiprocessor);
    fprintf(arquivo, "motores_copia=%d\nlimite_tempo_kernel=%d\nrazao_fp32_fp64=%d\n",
            d->motores_copia, d->limite_tempo_kernel, d->razao_fp32_fp64);
    fprintf(arquivo, "driver_cuda=%d.%d\nruntime_cuda=%d.%d\n",
            d->versao_driver / 1000, (d->versao_driver % 1000) / 10,
            d->versao_runtime / 1000, (d->versao_runtime % 1000) / 10);
#if defined(__CUDACC_VER_MAJOR__)
    fprintf(arquivo, "nvcc=%d.%d.%d\n",
            __CUDACC_VER_MAJOR__, __CUDACC_VER_MINOR__, __CUDACC_VER_BUILD__);
#endif
#if defined(_MSC_VER)
    fprintf(arquivo, "compilador_host=MSVC %d\n", _MSC_FULL_VER);
#elif defined(__VERSION__)
    fprintf(arquivo, "compilador_host=%s\n", __VERSION__);
#endif
    fprintf(arquivo, "kernel_sm_binario=%d\nkernel_ptx=%d\n", k->versao_binario, k->versao_ptx);
    fprintf(arquivo, "registradores_por_thread=%d\nmemoria_local_bytes=%" PRIu64 "\n",
            k->registradores, (uint64_t)k->memoria_local);
    fprintf(arquivo, "memoria_compartilhada_estatica_bytes=%" PRIu64 "\n"
                     "memoria_constante_bytes=%" PRIu64 "\n",
            (uint64_t)k->memoria_compartilhada, (uint64_t)k->memoria_constante);
    fprintf(arquivo, "max_threads_bloco_kernel=%d\nblocos_ativos_por_sm=%d\nocupacao_teorica=%.4f\n",
            k->max_threads_bloco, k->blocos_por_sm, k->ocupacao_teorica);
    fprintf(arquivo,
            "tempo_h2d=evento: copia dos parametros para __constant__\n"
            "tempo_kernel=eventos: soma dos intervalos de cada lancamento por faixa\n"
            "tempo_d2h=eventos: soma das copias D2H das faixas, no stream de copia (%s)\n"
            "tempo_total=evento: inicio da H2D ate o fim da ultima D2H; setup e escrita excluidos\n"
            "tempo_sobreposto=residuo h2d + kernel + d2h - total; sobreposicao aumenta,\n"
            "  lacunas entre eventos e reset de filas reduzem o residuo\n"
            "tempo_total_host=relogio do host em volta do mesmo intervalo (diagnostico)\n"
            "setup=contexto CUDA, consultas, sondagem de SMs, cudaMalloc, host e eventos\n"
            "aquecimento=execucoes completas descartadas antes das repeticoes medidas\n"
            "metricas=medianas das repeticoes; valores individuais em _reps.csv\n"
            "escrita=binario e PPM opcional; CSV e metadados excluidos\n"
            "passos_warp=soma, sobre os warps, das iteracoes do laco de escape que o\n"
            "  warp executou (= maior numero de atualizacoes entre suas lanes, por rodada em\n"
            "  realocacao); pixel/dinamico: calculado no host a partir da matriz e\n"
            "  do mapeamento fixo; realocacao: contado em uma execucao extra\n"
            "eficiencia_simt=trabalho_total / (32 x passos_warp); 1 = nenhuma lane\n"
            "  ociosa no laco de escape\n"
            "sms_alvo=SMs que podem trabalhar (--sms ou todos): denominador da eficiencia\n",
            mb_nome_memoria(r->cfg->memoria_host));
    if (r->perfil->executado)
        fprintf(arquivo,
                "perfil=execucao extra com a versao instrumentada do kernel, depois das\n"
                "  repeticoes medidas (que usam a versao sem instrumentacao)\n"
                "fbc_sm_tempo=(Tmax - Tmin) / Tmax; T de um SM = do inicio do primeiro ao\n"
                "  fim do ultimo bloco ativo que rodou nele (%%globaltimer, ns)\n"
                "fbc_sm_trabalho=idem com a soma das iteracoes dos blocos de cada SM\n"
                "fbc_bloco_tempo=idem entre as duracoes dos blocos: mede a heterogeneidade\n"
                "  das tarefas, nao o desbalanceamento entre SMs\n"
                "perfil_limitacoes=%%globaltimer pode avancar em passos de ~1 us; a\n"
                "  instrumentacao acrescenta 2 barreiras e atomicos por bloco; com\n"
                "  faixas, o tempo do SM inclui os intervalos entre os kernels; o\n"
                "  %%smid e lido no fim do bloco (raramente muda apos preempcao)\n");
    return mb_fechar_saida(arquivo, erro, erro_cap);
}

/* ===== Programa principal ===== */

static void mb_criar_eventos(MbExecucao *e)
{
    CUDA_VERIFICAR(cudaEventCreate(&e->inicio));
    CUDA_VERIFICAR(cudaEventCreate(&e->h2d));
    e->eventos = 2;
    for (int b = 0; b < e->faixas; ++b) {
        CUDA_VERIFICAR(cudaEventCreate(&e->kernel_ini[b]));
        CUDA_VERIFICAR(cudaEventCreate(&e->kernel_fim[b]));
        CUDA_VERIFICAR(cudaEventCreate(&e->copia_ini[b]));
        CUDA_VERIFICAR(cudaEventCreate(&e->copia_fim[b]));
        e->eventos += 4;
    }
}

static void mb_liberar_execucao(MbExecucao *e)
{
    if (e->eventos > 0) {
        cudaEventDestroy(e->inicio);
        cudaEventDestroy(e->h2d);
        for (int b = 0; 2 + 4 * b < e->eventos; ++b) {
            cudaEventDestroy(e->kernel_ini[b]);
            cudaEventDestroy(e->kernel_fim[b]);
            cudaEventDestroy(e->copia_ini[b]);
            cudaEventDestroy(e->copia_fim[b]);
        }
    }
    if (e->copia) cudaStreamDestroy(e->copia);
    if (e->d_contadores) cudaFree(e->d_contadores);
    if (e->d_perfil) cudaFree(e->d_perfil);
    *e = MbExecucao();  /* zera tudo (dim3 tem construtor: memset nao serve) */
}

static int mb_main(int argc, char **argv)
{
    MbConfig cfg;
    MbDispositivo disp;
    MbKernelInfo kinfo;
    MbParametros param;
    MbExecucao exe;
    MbComparacao comparacao;
    MbResumo resumo;
    MbResumoPerfil resumo_perfil;
    MbTempos *tempos = NULL;
    MbTempos descartado, tempo_perfil;
    MbRegistroBloco *h_perfil = NULL;
    MbSmPerfil *sms_perfil = NULL;
    unsigned int num_sms_perfil = 0;
    unsigned long long base_perfil = 0;
    int32_t *d_contagens = NULL, *h_contagens = NULL;
    size_t total_pixels = 0, bytes = 0, bytes_extra = 0, memoria_livre = 0, memoria_total = 0;
    int estado, num_dispositivos = 0, threads;
    int resultado = EXIT_FAILURE, deterministico = 1, ok;
    double inicio_setup, tempo_setup, inicio_escrita, tempo_escrita;
    uint64_t trabalho;
    char erro[1024] = {0};
    char sms_lista[1024] = {0};

    mb_config_padrao(&cfg);
    memset(&comparacao, 0, sizeof(comparacao));
    memset(&resumo_perfil, 0, sizeof(resumo_perfil));
    exe = MbExecucao();
    estado = mb_ler_argumentos(argc, argv, &cfg, erro, sizeof(erro));
    if (estado == 1) {
        mb_ajuda(stdout, argv[0]);
        return EXIT_SUCCESS;
    }
    if (estado < 0) {
        fprintf(stderr, "%s\n", erro);
        mb_ajuda(stderr, argv[0]);
        return EXIT_FAILURE;
    }
    mb_total_pixels(&cfg, &total_pixels);
    bytes = total_pixels * sizeof(int32_t);
    threads = cfg.bloco_x * cfg.bloco_y;

    /* ---- Setup (fora do tempo medido) ---- */
    inicio_setup = mb_agora();
    CUDA_VERIFICAR(cudaGetDeviceCount(&num_dispositivos));
    if (cfg.dispositivo >= num_dispositivos) {
        fprintf(stderr, "Dispositivo %d inexistente (%d GPU(s) CUDA encontradas).\n",
                cfg.dispositivo, num_dispositivos);
        return EXIT_FAILURE;
    }
    CUDA_VERIFICAR(cudaSetDevice(cfg.dispositivo));
    CUDA_VERIFICAR(cudaFree(0));  /* forca a criacao do contexto aqui */
    mb_consultar_dispositivo(cfg.dispositivo, &disp);
    if (cfg.bloco_x > disp.prop.maxThreadsDim[0] || cfg.bloco_y > disp.prop.maxThreadsDim[1] ||
        threads > disp.prop.maxThreadsPerBlock) {
        fprintf(stderr, "Bloco %dx%d excede o limite do dispositivo.\n", cfg.bloco_x, cfg.bloco_y);
        return EXIT_FAILURE;
    }
    mb_consultar_kernel(&cfg, &disp, &kinfo);
    if (cfg.perfil || cfg.kernel == MB_KERNEL_REALOCACAO) {
        cudaFuncAttributes atributos_perfil;
        const void *funcao = !cfg.perfil ? (const void *)mb_kernel_realocacao<false, true>
            : cfg.kernel == MB_KERNEL_DINAMICO ? (const void *)mb_kernel_dinamico<true>
            : cfg.kernel == MB_KERNEL_REALOCACAO ? (const void *)mb_kernel_realocacao<true>
                                               : (const void *)mb_kernel_pixel<true>;
        CUDA_VERIFICAR(cudaFuncGetAttributes(&atributos_perfil, funcao));
        if (atributos_perfil.maxThreadsPerBlock < kinfo.max_threads_bloco)
            kinfo.max_threads_bloco = atributos_perfil.maxThreadsPerBlock;
    }
    if (threads > kinfo.max_threads_bloco || kinfo.blocos_por_sm < 1) {
        fprintf(stderr, "Bloco %dx%d excede os recursos deste kernel (limite: %d threads).\n",
                cfg.bloco_x, cfg.bloco_y, kinfo.max_threads_bloco);
        return EXIT_FAILURE;
    }
    exe.bloco = dim3((unsigned)cfg.bloco_x, (unsigned)cfg.bloco_y, 1);
    if (mb_kernel_persistente(cfg.kernel)) {
        /* So os blocos que cabem ao mesmo tempo: os demais nunca rodariam
           junto com os primeiros e a fila ja reparte todo o trabalho. */
        long long blocos = cfg.blocos_persistentes > 0
                               ? (long long)cfg.blocos_persistentes
                               : (long long)kinfo.blocos_por_sm * disp.prop.multiProcessorCount;
        if (blocos < 1) {
            fprintf(stderr, "Nenhum bloco %dx%d do kernel %s cabe em um SM.\n",
                    cfg.bloco_x, cfg.bloco_y, mb_nome_kernel(cfg.kernel));
            return EXIT_FAILURE;
        }
        /* A fila e um unsigned int; cada warp pode pedir no maximo uma vez
           depois que ela acaba (ate 32 indices), dai a folga. */
        if ((unsigned long long)total_pixels + (unsigned long long)blocos * (unsigned)threads >
            (unsigned long long)UINT_MAX) {
            fprintf(stderr, "Imagem grande demais para a fila de 32 bits dos kernels persistentes.\n");
            return EXIT_FAILURE;
        }
        exe.grade_persistente = dim3((unsigned)blocos, 1, 1);
    }
    mb_planejar_faixas(&cfg, &exe);
    const dim3 grade_lancada = mb_grade_faixa(&cfg, &exe, exe.linhas_faixa);
    if ((long long)grade_lancada.x > (long long)disp.prop.maxGridSize[0] ||
        (long long)grade_lancada.y > (long long)disp.prop.maxGridSize[1]) {
        fprintf(stderr, "Grade %ux%u excede o limite do dispositivo (%dx%d).\n",
                grade_lancada.x, grade_lancada.y, disp.prop.maxGridSize[0], disp.prop.maxGridSize[1]);
        return EXIT_FAILURE;
    }
    exe.registros = cfg.perfil ? mb_contar_blocos(&cfg, &exe) : 0;
    if (mb_kernel_persistente(cfg.kernel)) bytes_extra += (size_t)exe.faixas * sizeof(MbContadores);
    if (exe.registros > (SIZE_MAX - bytes_extra) / sizeof(MbRegistroBloco)) {
        fprintf(stderr, "Perfil grande demais para o espaco de enderecos.\n");
        return EXIT_FAILURE;
    }
    bytes_extra += exe.registros * sizeof(MbRegistroBloco);
    CUDA_VERIFICAR(cudaMemGetInfo(&memoria_livre, &memoria_total));
    if (bytes > memoria_livre || bytes_extra > memoria_livre - bytes) {
        fprintf(stderr, "Matriz (%.1f MiB) e auxiliares (%.1f MiB) nao cabem nos %.1f MiB "
                        "livres da GPU.\n",
                bytes / 1048576.0, bytes_extra / 1048576.0, memoria_livre / 1048576.0);
        return EXIT_FAILURE;
    }
    mb_preparar_parametros(&cfg, &param);
    if (cfg.sms > 0 &&
        !mb_escolher_sms(&cfg, &disp, &param, sms_lista, sizeof(sms_lista), erro, sizeof(erro))) {
        fprintf(stderr, "%s\n", erro);
        return EXIT_FAILURE;
    }

    /* Passo 1: alocar no device; buffer do host pinned (DMA direto) ou paginavel. */
    CUDA_VERIFICAR(cudaMalloc((void **)&d_contagens, bytes));
    if (cfg.memoria_host == MB_HOST_PINNED) {
        CUDA_VERIFICAR(cudaMallocHost((void **)&h_contagens, bytes));
    } else {
        h_contagens = (int32_t *)malloc(bytes);
        if (!h_contagens) {
            fprintf(stderr, "Memoria insuficiente no host.\n");
            goto finalizar;
        }
    }
    if (mb_kernel_persistente(cfg.kernel))
        CUDA_VERIFICAR(cudaMalloc((void **)&exe.d_contadores,
                                  (size_t)exe.faixas * sizeof(MbContadores)));
    if (cfg.perfil) {
        CUDA_VERIFICAR(cudaMalloc((void **)&exe.d_perfil, exe.registros * sizeof(MbRegistroBloco)));
        h_perfil = (MbRegistroBloco *)malloc(exe.registros * sizeof(MbRegistroBloco));
        if (!h_perfil) {
            fprintf(stderr, "Memoria insuficiente para o perfil.\n");
            goto finalizar;
        }
    }
    tempos = (MbTempos *)calloc((size_t)cfg.repeticoes, sizeof(*tempos));
    if (!tempos) {
        fprintf(stderr, "Memoria insuficiente para os tempos.\n");
        goto finalizar;
    }
    /* Stream das copias: nao bloqueante, para nao sincronizar com os kernels
       do stream padrao (legado) e permitir a sobreposicao. */
    CUDA_VERIFICAR(cudaStreamCreateWithFlags(&exe.copia, cudaStreamNonBlocking));
    mb_criar_eventos(&exe);
    tempo_setup = mb_agora() - inicio_setup;

    /* ---- Aquecimento descartado (Aula 13) e repeticoes medidas ---- */
    for (int a = 0; a < cfg.aquecimento; ++a)
        mb_executar_pipeline(&cfg, &param, &exe, d_contagens, h_contagens, false, false, &descartado);
    for (int r = 0; r < cfg.repeticoes; ++r) {
        mb_executar_pipeline(&cfg, &param, &exe, d_contagens, h_contagens, false, false, &tempos[r]);
        tempos[r].hash = mb_hash(h_contagens, total_pixels);
        if (tempos[r].hash != tempos[0].hash) deterministico = 0;
    }
    trabalho = mb_trabalho_total(h_contagens, total_pixels, cfg.max_iter);
    if (cfg.kernel != MB_KERNEL_REALOCACAO) {
        const uint64_t passos = mb_passos_warp_estaticos(&cfg, h_contagens);
        for (int r = 0; r < cfg.repeticoes; ++r) tempos[r].passos_warp = passos;
    }

    /* ---- Diagnostico em uma execucao extra, fora das medidas ---- */
    if (cfg.perfil || cfg.kernel == MB_KERNEL_REALOCACAO) {
        mb_executar_pipeline(&cfg, &param, &exe, d_contagens, h_contagens,
                             cfg.perfil != 0, cfg.kernel == MB_KERNEL_REALOCACAO, &tempo_perfil);
        if (mb_hash(h_contagens, total_pixels) != tempos[0].hash) {
            fprintf(stderr, "ERRO: a execucao instrumentada produziu outra matriz.\n");
            goto finalizar;
        }
        if (cfg.kernel == MB_KERNEL_REALOCACAO)
            for (int r = 0; r < cfg.repeticoes; ++r) tempos[r].passos_warp = tempo_perfil.passos_warp;
    }

    if (cfg.perfil) {
        CUDA_VERIFICAR(cudaMemcpy(h_perfil, exe.d_perfil, exe.registros * sizeof(MbRegistroBloco),
                                  cudaMemcpyDeviceToHost));
        if (!mb_resumir_perfil(h_perfil, exe.registros, &sms_perfil, &num_sms_perfil,
                               &base_perfil, &resumo_perfil)) {
            fprintf(stderr, "Memoria insuficiente para resumir o perfil.\n");
            goto finalizar;
        }
        resumo_perfil.tempo_kernel = tempo_perfil.kernel;
    }

    if (cfg.referencia[0] &&
        !mb_comparar_referencia(&cfg, h_contagens, total_pixels, &comparacao,
                                erro, sizeof(erro))) {
        fprintf(stderr, "%s\n", erro);
        goto finalizar;
    }

    /* ---- Escrita em disco, reportada separadamente ---- */
    inicio_escrita = mb_agora();
    ok = mb_salvar_binario(&cfg, h_contagens, total_pixels, erro, sizeof(erro));
    if (ok && cfg.ppm) ok = mb_salvar_ppm(&cfg, h_contagens, erro, sizeof(erro));
    tempo_escrita = mb_agora() - inicio_escrita;

    resumo.cfg = &cfg;
    resumo.disp = &disp;
    resumo.kinfo = &kinfo;
    resumo.tempos = tempos;
    resumo.comparacao = &comparacao;
    resumo.exe = &exe;
    resumo.perfil = &resumo_perfil;
    resumo.sms_lista = sms_lista;
    resumo.grade = grade_lancada;
    resumo.tempo_setup = tempo_setup;
    resumo.tempo_escrita = tempo_escrita;
    resumo.trabalho = trabalho;
    resumo.deterministico = deterministico;
    if (ok) ok = mb_salvar_metricas(&resumo, erro, sizeof(erro));
    if (ok) ok = mb_salvar_repeticoes(&resumo, erro, sizeof(erro));
    if (ok) ok = mb_salvar_ambiente(&resumo, erro, sizeof(erro));
    if (ok && cfg.perfil)
        ok = mb_salvar_perfil(&cfg, h_perfil, exe.registros, sms_perfil, num_sms_perfil,
                              base_perfil, erro, sizeof(erro));
    if (!ok) {
        fprintf(stderr, "%s\n", erro);
        goto finalizar;
    }

    {
        double *aux = (double *)malloc((size_t)cfg.repeticoes * sizeof(double));
        if (aux) {
            printf("CUDA %s | %s | %dx%d | bloco %dx%d, grade %ux%u, faixas %d | %s | "
                   "kernel %.6f s | total %.6f s (H2D %.6f, D2H %.6f, sobreposto %.6f) | "
                   "SIMT %.1f%% | escrita %.6f s\n",
                   mb_nome_kernel(cfg.kernel), mb_nome_caso(cfg.caso), cfg.width, cfg.height,
                   cfg.bloco_x, cfg.bloco_y, grade_lancada.x, grade_lancada.y, exe.faixas, disp.prop.name,
                   mb_mediana(tempos, cfg.repeticoes, MB_T_KERNEL, aux),
                   mb_mediana(tempos, cfg.repeticoes, MB_T_TOTAL, aux),
                   mb_mediana(tempos, cfg.repeticoes, MB_T_H2D, aux),
                   mb_mediana(tempos, cfg.repeticoes, MB_T_D2H, aux),
                   mb_mediana(tempos, cfg.repeticoes, MB_T_SOBREPOSTO, aux),
                   100.0 * mb_eficiencia_simt(
                               trabalho, mb_mediana(tempos, cfg.repeticoes, MB_T_PASSOS, aux)),
                   tempo_escrita);
            free(aux);
        }
        if (cfg.sms > 0) printf("SMs permitidos (%%smid): %s\n", sms_lista);
        if (resumo_perfil.executado)
            printf("Perfil: %d SMs usados | FBC por SM: tempo %.4f, trabalho %.4f | "
                   "kernel instrumentado %.6f s\n",
                   resumo_perfil.sms_usados, resumo_perfil.fbc_sm_tempo,
                   resumo_perfil.fbc_sm_trabalho, resumo_perfil.tempo_kernel);
    }
    resultado = EXIT_SUCCESS;
    if (!deterministico) {
        fprintf(stderr, "ERRO: a matriz mudou entre repeticoes (hash diferente).\n");
        resultado = EXIT_FAILURE;
    }
    if (comparacao.executada) {
        printf("Referencia: %" PRIu64 " pixels divergentes (%.6f%%), diferenca maxima %"
               PRId64 " -> %s\n",
               comparacao.divergentes, comparacao.percentual, comparacao.diferenca_maxima,
               comparacao.divergentes == 0 ? "IDENTICO"
               : comparacao.dentro_limites ? "DENTRO DOS LIMITES" : "FORA DOS LIMITES");
        if (!comparacao.dentro_limites && resultado == EXIT_SUCCESS)
            resultado = MB_SAIDA_CORRETUDE_FALHOU;
    }

finalizar:
    /* Passo 5: liberar recursos do device e do host. */
    mb_liberar_execucao(&exe);
    free(tempos);
    free(h_perfil);
    free(sms_perfil);
    if (h_contagens) {
        if (cfg.memoria_host == MB_HOST_PINNED) cudaFreeHost(h_contagens);
        else free(h_contagens);
    }
    if (d_contagens) cudaFree(d_contagens);
    return resultado;
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv)
{
    std::vector<std::string> textos(argc);
    std::vector<char *> argumentos(argc + 1, nullptr);
    for (int i = 0; i < argc; ++i) {
        const int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1,
                                          nullptr, 0, nullptr, nullptr);
        if (!n) return EXIT_FAILURE;
        textos[i].resize(n);
        argumentos[i] = &textos[i][0];
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, argv[i], -1,
                                 argumentos[i], n, nullptr, nullptr)) return EXIT_FAILURE;
    }
    return mb_main(argc, argumentos.data());
}
#else
int main(int argc, char **argv)
{
    return mb_main(argc, argv);
}
#endif
