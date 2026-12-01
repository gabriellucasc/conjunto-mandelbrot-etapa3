# Projeto 1 — Conjunto de Mandelbrot · Etapa 3 (CUDA)

DEC107 — Processamento Paralelo · UESC · 2026.2

**Autores:** Gabriel Oliveira Lucas César · Ronaldo Ribeiro Porto Filho

## Sobre

Implementação do conjunto de Mandelbrot em GPU com CUDA pelo método de *escape-time*. O projeto compara a versão CUDA com a referência serial da Etapa 3 e com os resultados de OpenMP e MPI das etapas anteriores.

## Estrutura do projeto

```text
├── src/                      Código serial e CUDA
├── codigos_auxiliares/        Compilação, coleta, validação e análise
├── resultados/
│   ├── referencias/          Dados das Etapas 1 e 2
│   └── <coleta>.dados/        Medições brutas, perfis, matrizes, tabelas e gráficos
└── output/                   Executáveis, testes rápidos e validações locais
```

O CSV consolidado e o registro do ambiente ficam em `resultados/`. O arquivo `gera_mandelbrot.py` contém a referência fornecida pelo professor.

## Implementação

O cálculo usa dupla precisão (FP64). A matriz `.bin` é `int32` em ordem de linhas, com índice de escape de base zero e `MAX_ITER` para pontos que não escapam. A versão principal usa FMA explícita em FP64. `--fmad=false` desativa contrações implícitas, e `-DMB_SEM_FMA` gera a variante diagnóstica.

| Kernel | Estratégia |
|---|---|
| `pixel` | Uma thread por pixel em uma grade 2D. |
| `dinamico` | Blocos persistentes retiram ladrilhos de uma fila atômica. |
| `realocacao` | Lanes livres recebem novos pixels a cada rodada do warp. |

### Métricas

| Métrica | Definição |
|---|---|
| Tempos | H2D, kernel e D2H medidos por eventos. O total é o intervalo do fluxo e inclui lacunas e sobreposição. Setup e escrita ficam à parte. |
| Speedup e eficiência | Tempo serial dividido pelo tempo total CUDA ou pelo tempo de kernel. A eficiência usa o speedup total dividido pelos SMs-alvo. |
| FBC | `(Tmax − Tmin) / Tmax` por bloco ou SM, em uma execução de perfil. O FBC de trabalho usa as iterações executadas por SM. |
| Eficiência SIMT | Iterações úteis divididas por `32 × passos de warp`. Um escape no índice `i` representa `i + 1` iterações úteis. |

`--sms K` aplica um filtro em software. O perfil distingue SMs-alvo de SMs observados. As séries forte e fraca com esse filtro são aproximações. A série com a GPU inteira mede o efeito do tamanho da imagem.

## Ambiente

- GPU NVIDIA, driver e CUDA Toolkit compatíveis com a arquitetura da GPU.
- Windows com MSVC Build Tools x64 e Windows SDK, ou Linux com GCC e OpenMP.
- Python 3, NumPy e matplotlib.

## Como executar

Execute os comandos a partir da raiz do projeto. No Windows, use o *Developer PowerShell for VS* em x64. Os exemplos usam `sm_120`. Ajuste `$arch` para a sua GPU.

### 1. Conferir as ferramentas

```powershell
nvidia-smi
nvcc --version
where.exe cl
python -c "import numpy, matplotlib"
$arch = 'sm_120'
```

### 2. Compilar

```powershell
python codigos_auxiliares/benchmark.py --preset smoke --arch $arch --compilar-apenas
python codigos_auxiliares/benchmark.py --preset oficial --arch $arch --compilar-apenas
```

Compila o serial e as duas variantes CUDA em `output/exe/`, sem executar os programas.

### 3. Teste rápido

```powershell
$smoke = "output/smoke/smoke_$(Get-Date -Format yyyyMMdd_HHmmss_fff).csv"
python codigos_auxiliares/benchmark.py --preset smoke --arch $arch --csv $smoke
```

O teste deve terminar com zero execuções inválidas. Os dados ficam separados da coleta oficial.

### 4. Validação de corretude

```powershell
.\codigos_auxiliares\validar_cuda.ps1
```

Confere os três kernels no retangular 127 × 95 e nos casos padrão e zoom de 4096². O script compara as matrizes com o serial e valida os casos oficiais contra o Python do professor. Os arquivos ficam em uma nova pasta `output/validacao_*`. Em caso de falha, interrompa antes da coleta. Se necessário, ajuste as faixas dos casos de 4096² com `-Faixas 32`.

### 5. Teste de TDR

```powershell
$opcoes = @('--arch',$arch,'--faixas-base','16','--faixas-forte','32','--faixas-fraca','32')
python codigos_auxiliares/benchmark.py --preset oficial @opcoes --testar-tdr
```

O teste amostra lançamentos longos. Se o watchdog interromper um deles, ajuste a opção de faixas indicada, repita o teste e mantenha os valores aprovados na coleta.

### 6. Bateria experimental

```powershell
$csv = "resultados/cuda_$(Get-Date -Format yyyyMMdd_HHmmss_fff).csv"
python codigos_auxiliares/benchmark.py --preset oficial @opcoes --csv $csv --dry-run
python codigos_auxiliares/benchmark.py --preset oficial @opcoes --csv $csv
```

`--dry-run` mostra o plano. Use `--resume` para retomar o mesmo plano com o mesmo CSV. Para mudar a configuração ou rodar um preset isolado, escolha outro CSV. A pasta `.dados/` contém `plano.json`, `brutos/`, `perfil/`, `ref/` e o marcador `concluido`.

### 7. Validar os resultados

```powershell
$dados = [IO.Path]::ChangeExtension($csv, '.dados')
python codigos_auxiliares/validar_professor.py --ref-dir "$dados/ref" --saida "$dados/validacao.md"
```

### 8. Gerar tabelas e gráficos

```powershell
python codigos_auxiliares/analise.py --csv $csv
```

As saídas ficam em `.dados/tabelas/` e `.dados/graficos/`.

## Mapa do relatório

| Tema | Onde consultar |
|---|---|
| Kernels e ambiente | `src/mandelbrot_cuda.cu` e `<coleta>.ambiente.md` |
| Corretude e FMA | `hash_ok` no CSV, `validacao.md` e `tabelas/fma.csv` |
| Tempos, blocos e comparação entre etapas | `tabelas/tempos_*.csv`, `blocos_*.csv` e `paradigmas.csv` |
| Divergência de warps e balanceamento | `perfil/` e `tabelas/mitigacao_*.csv` |
| Escalabilidade e transferências | `tabelas/strong_*.csv`, `weak.csv`, `fraca_tamanho.csv` e `transferencia.csv` |

Os caminhos de validação, tabelas e perfis partem de `<coleta>.dados/`.

## Corretude

A versão principal deve produzir matrizes idênticas às do serial. Na comparação bruta com o professor, valem simultaneamente até **0,01% de pixels divergentes** e diferença absoluta máxima de **uma iteração**. Divergências toleradas exigem justificativa técnica. A variante sem FMA é registrada separadamente.

Os testes históricos por emulação em CPU referem-se à versão anterior. O serial atual já foi compilado. A compilação CUDA e a validação da versão atual em GPU e contra o professor estão pendentes.

## Resultados

*A preencher após a bateria oficial.*

## Relatório

*A adicionar após a análise dos resultados.*

## Nota de Transparência sobre o Uso de IA

Declaramos o uso de Claude Code no planejamento, na implementação inicial e nos scripts, de ChatGPT na organização dos requisitos e da metodologia e de Codex na revisão técnica, nas correções, na compilação serial e na documentação. A revisão e a validação finais ficam a cargo dos autores.

**Gabriel Oliveira Lucas César — [data] — [assinatura]**  
**Ronaldo Ribeiro Porto Filho — [data] — [assinatura]**
