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
│   └── <coleta>.dados/        Medições brutas, perfis, tabelas, gráficos e validação
├── relatorio_etapa3.pdf      Relatório final da Etapa 3
└── output/                   Executáveis, testes rápidos e validações locais (fora do Git)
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

A coleta oficial (30/11/2026) usou uma NVIDIA GeForce RTX 5060 (Blackwell, capacidade computacional 12.0, 30 SMs, razão FP32/FP64 de 64), Intel Core i7-14700KF com 32 GiB de RAM, Windows 11 com WDDM e *watchdog* (TDR) ativo, driver 621.40, CUDA Toolkit 13.3 e MSVC x64. Os detalhes estão em `resultados/cuda_20261130_183018_263.ambiente.md`.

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

`--dry-run` mostra o plano. Use `--resume` para retomar o mesmo plano com o mesmo CSV. Para mudar a configuração ou rodar um preset isolado, escolha outro CSV. A pasta `.dados/` contém `plano.json`, `brutos/`, `perfil/`, `ref/` e o marcador `concluido`. A pasta `ref/` guarda as matrizes `.bin` (64 MiB cada em 4096²) e não é versionada; os SHA-256 de cada matriz estão em `validacao.md`.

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

Na coleta oficial, o serial e os três kernels produziram matrizes **idênticas à referência Python do professor** nos casos padrão e zoom de 4096² (0 pixels divergentes; mesmo SHA-256 entre serial, CUDA e Python). Todas as 198 execuções CUDA da versão principal reproduziram o SHA-256 do serial. A variante diagnóstica sem FMA diverge: 786 pixels (0,004685%, diferença máxima 461) no padrão e 19 310 pixels (0,115097%, diferença máxima 1208) no zoom. Isso mostra que a ordem e o arredondamento das operações FP64 decidem o resultado perto da fronteira do fractal. O relatório completo está em `resultados/cuda_20261130_183018_263.dados/validacao.md`.

Os SHA-256 dos fontes registrados em `<coleta>.ambiente.md` foram calculados na cópia de trabalho do Windows, com fim de linha CRLF. No repositório os fontes estão com LF; convertidos para CRLF, reproduzem exatamente os valores registrados.

## Resultados

A bateria oficial (`resultados/cuda_20261130_183018_263.csv`) registrou **216 processos válidos**: 12 seriais e 204 CUDA em 68 configurações, com três rodadas embaralhadas e, em cada processo CUDA, um aquecimento e cinco repetições medidas. Nenhuma execução foi inválida ou inviável. Os tempos abaixo são medianas em 4096²; o total CUDA inclui H2D, kernel e D2H e exclui a escrita em disco.

| Caso | Serial | Pixel (melhor bloco) | Realocação, R = 8 | Speedup máximo |
|---|---:|---:|---:|---:|
| Padrão | 7,480 s | 191,7 ms (8 × 32) | 189,0 ms | 39,6× |
| Zoom | 3,448 s | 146,4 ms (8 × 8) | 102,9 ms | 33,5× |

- **Blocos:** as 11 geometrias tiveram 26 registradores por thread e ocupação teórica de 100%, exceto 32 × 32 (66,7%). Blocos estreitos (largura 8) foram os mais rápidos, sobretudo no zoom, por agruparem órbitas de custo parecido no mesmo warp.
- **Divergência de warps:** no zoom, a Realocação elevou a eficiência SIMT de 54,4% (Pixel 16 × 16) para 87,5% com R = 8 e reduziu o tempo total em 32,8%. No padrão, em que o Pixel já tinha 95,6% de SIMT, o ganho foi de 2,7%. O Dinâmico manteve o SIMT do Pixel e ficou cerca de 0,4% mais lento.
- **Balanceamento:** os FBCs de tempo entre SMs ficaram abaixo de 0,007 em todos os kernels; a distribuição pelo hardware ou pelas filas já equilibra os SMs. O problema central é a ociosidade das lanes dentro do warp, não a carga entre SMs.
- **Escalabilidade forte** (Dinâmico, 1 → 30 SMs): speedup de 27,8× (eficiência 92,8%) no padrão e 26,5× (88,5%) no zoom.
- **Escalabilidade fraca** (pixels por SM constantes, 1, 4 e 16 SMs): o kernel ficou em cerca de 5,5 s em todos os pontos (eficiência de 100–102%).
- **Transferências:** em 4096², a D2H da matriz levou 4,7 ms (cerca de 2,4% do total). *Pinned* atingiu 14,3 GB/s, contra 8,2–11 GB/s da memória paginável. A sobreposição por faixas reduziu o total em cerca de 2,3%.
- **FMA:** a variante sem FMA foi cerca de 3% mais lenta e divergiu da referência; a FMA explícita é necessária para a igualdade com o professor.
- **Comparação entre etapas** (padrão, contextual: máquinas, compiladores e seriais diferentes): OpenMP 9,95× com 12 threads, MPI 8,68× com 12 processos e CUDA 39,6× com 30 SMs.

Tabelas e gráficos estão em `resultados/cuda_20261130_183018_263.dados/tabelas/` e `graficos/`.

## Relatório

A metodologia, os resultados e a discussão estão em [relatorio_etapa3.pdf](relatorio_etapa3.pdf).

## Nota de Transparência sobre o Uso de IA

Declaramos que este projeto contou com o auxílio das ferramentas de IA **Claude Code (Anthropic), ChatGPT (OpenAI) e Codex (OpenAI)**, exclusivamente para as tarefas de: planejamento, implementação inicial e elaboração dos scripts (Claude Code); organização dos requisitos, contextualização acadêmica, orientação metodológica, acompanhamento da coleta e interpretação dos resultados (ChatGPT); e auditoria técnica, correções e revisão dos scripts, compilação serial, documentação e elaboração e conferência do relatório em LaTeX (Codex). Como autores, atestamos que revisamos, testamos e validamos criticamente todo o conteúdo gerado, assumindo total e exclusiva responsabilidade pela correção lógica do código, precisão dos relatórios de desempenho e integridade acadêmica do material entregue.

**Gabriel Oliveira Lucas César — 01/12/2026**  
**Ronaldo Ribeiro Porto Filho — 01/12/2026**
