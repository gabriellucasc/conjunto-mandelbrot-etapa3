# Validação binária da Etapa 3

- Referência Python: gera_mandelbrot.py (SHA-256 `eb9a1ede4a344029822c1766ab5bb18decdeeaa7052e661264c27afd1bc93634`).
- Python 3.13.3, NumPy 2.4.3.
- Despacho NumPy complex128: X86_V3.
- Matriz: 4096 × 4096, int32 little-endian, row-major.
- Escapes usam índice de base zero. Pontos que atingem o limite sem escapar recebem MAX_ITER.
- Critério externo: comparação bruta, até 0,01% de divergências e diferença máxima de uma iteração.
- Critério interno da baseline: igualdade exata com o sequencial.
- Arquivos com prefixo cuda-sem-fma são diagnósticos e não entram no veredito.

## Padrão

| Arquivo | Pixels divergentes | % divergente | Diferença máxima | Situação |
|---|---:|---:|---:|---|
| sequencial_padrao_4096.bin × Python | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda-sem-fma_pixel_padrao_4096.bin (sem FMA) × Python | 786 | 0.004685% | 461 | FORA DOS LIMITES |
| cuda-sem-fma_pixel_padrao_4096.bin (sem FMA) × sequencial | 786 | 0.004685% | 461 | FORA DOS LIMITES |
| cuda_dinamico_padrao_4096.bin × Python | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_dinamico_padrao_4096.bin × sequencial | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_pixel_padrao_4096.bin × Python | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_pixel_padrao_4096.bin × sequencial | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_realocacao_padrao_4096.bin × Python | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_realocacao_padrao_4096.bin × sequencial | 0 | 0.000000% | 0 | IDÊNTICO |

- resultados/cuda_20261130_183018_263.dados/ref/sequencial_padrao_4096.bin: SHA-256 `3c8c64d29ab1d0519860eb8291990b59abc25424e6be1a6b8a80213c461e4c23`.
- resultados/cuda_20261130_183018_263.dados/ref/cuda-sem-fma_pixel_padrao_4096.bin: SHA-256 `3b67b2036b5604a667facee66b632638498edc8059cdc3a0be4351a8cda17331`. Exemplos: (y=852, x=2598: Python=1000, arquivo=805), (y=864, x=2542: Python=457, arquivo=477), (y=902, x=2542: Python=1000, arquivo=853), (y=908, x=2609: Python=474, arquivo=467), (y=925, x=2474: Python=535, arquivo=504).
- resultados/cuda_20261130_183018_263.dados/ref/cuda_dinamico_padrao_4096.bin: SHA-256 `3c8c64d29ab1d0519860eb8291990b59abc25424e6be1a6b8a80213c461e4c23`.
- resultados/cuda_20261130_183018_263.dados/ref/cuda_pixel_padrao_4096.bin: SHA-256 `3c8c64d29ab1d0519860eb8291990b59abc25424e6be1a6b8a80213c461e4c23`.
- resultados/cuda_20261130_183018_263.dados/ref/cuda_realocacao_padrao_4096.bin: SHA-256 `3c8c64d29ab1d0519860eb8291990b59abc25424e6be1a6b8a80213c461e4c23`.

## Zoom — vale dos cavalos-marinhos

| Arquivo | Pixels divergentes | % divergente | Diferença máxima | Situação |
|---|---:|---:|---:|---|
| sequencial_zoom_4096.bin × Python | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda-sem-fma_pixel_zoom_4096.bin (sem FMA) × Python | 19310 | 0.115097% | 1208 | FORA DOS LIMITES |
| cuda-sem-fma_pixel_zoom_4096.bin (sem FMA) × sequencial | 19310 | 0.115097% | 1208 | FORA DOS LIMITES |
| cuda_dinamico_zoom_4096.bin × Python | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_dinamico_zoom_4096.bin × sequencial | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_pixel_zoom_4096.bin × Python | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_pixel_zoom_4096.bin × sequencial | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_realocacao_zoom_4096.bin × Python | 0 | 0.000000% | 0 | IDÊNTICO |
| cuda_realocacao_zoom_4096.bin × sequencial | 0 | 0.000000% | 0 | IDÊNTICO |

- resultados/cuda_20261130_183018_263.dados/ref/sequencial_zoom_4096.bin: SHA-256 `89ae9cd3ca20fb8158b087443c5a1a69a0cda23d78230a125cd7faa4de620340`.
- resultados/cuda_20261130_183018_263.dados/ref/cuda-sem-fma_pixel_zoom_4096.bin: SHA-256 `229e8cb11bb480a1281fcfc69f94d46d2b54a0b21b9ecc3096dcecf752c4a0ce`. Exemplos: (y=0, x=46: Python=749, arquivo=781), (y=0, x=108: Python=722, arquivo=678), (y=0, x=150: Python=607, arquivo=606), (y=0, x=666: Python=459, arquivo=458), (y=0, x=738: Python=678, arquivo=683).
- resultados/cuda_20261130_183018_263.dados/ref/cuda_dinamico_zoom_4096.bin: SHA-256 `89ae9cd3ca20fb8158b087443c5a1a69a0cda23d78230a125cd7faa4de620340`.
- resultados/cuda_20261130_183018_263.dados/ref/cuda_pixel_zoom_4096.bin: SHA-256 `89ae9cd3ca20fb8158b087443c5a1a69a0cda23d78230a125cd7faa4de620340`.
- resultados/cuda_20261130_183018_263.dados/ref/cuda_realocacao_zoom_4096.bin: SHA-256 `89ae9cd3ca20fb8158b087443c5a1a69a0cda23d78230a125cd7faa4de620340`.

**DENTRO DOS LIMITES NUMÉRICOS**

Divergências aceitas pela tolerância ainda requerem justificativa técnica.
