#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compara as matrizes int32 de CUDA e do serial com o gerador do professor."""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import inspect
from pathlib import Path
import platform
import sys
from typing import Callable

import numpy as np
from numpy.lib.introspect import opt_func_info

RAIZ = Path(__file__).resolve().parent.parent
REF = RAIZ / 'resultados' / 'resultados_consolidados.dados' / 'ref'
RESULTADOS = RAIZ / 'resultados'
PROFESSOR = Path(__file__).resolve().parent / 'gera_mandelbrot.py'
WIDTH = HEIGHT = 4096  # --res muda (so para testes; o oficial e 4096)
LIMITE_PERCENTUAL = 0.01
LIMITE_DIFERENCA = 1


@dataclass(frozen=True)
class Caso:
    nome: str
    iteracoes: int
    real_min: float
    real_max: float
    imag_min: float
    imag_max: float


def casos_oficiais() -> dict[str, Caso]:
    cx, cy, meia_largura = -0.743643887, 0.131825904, 3.0e-3 / 2.0
    return {
        'padrao': Caso('Padrão', 1000, -2.0, 1.0, -1.5, 1.5),
        'zoom': Caso('Zoom — vale dos cavalos-marinhos', 5000,
                     cx-meia_largura, cx+meia_largura,
                     cy-meia_largura, cy+meia_largura),
    }


def sha256(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open('rb') as arquivo:
        for bloco in iter(lambda: arquivo.read(8 * 1024 * 1024), b''):
            h.update(bloco)
    return h.hexdigest()


def carregar_binario(caminho: Path) -> np.memmap:
    if not caminho.is_file():
        raise FileNotFoundError(f'Binário ausente: {caminho}')
    esperado = WIDTH * HEIGHT * 4
    if caminho.stat().st_size != esperado:
        raise ValueError(f'{caminho.name}: tamanho {caminho.stat().st_size}; esperado {esperado} bytes')
    return np.memmap(caminho, dtype='<i4', mode='r', shape=(HEIGHT, WIDTH))


def carregar_funcao_professor(caminho: Path) -> Callable:
    """Extrai somente a funcao, sem executar o gerador de figuras."""
    codigo = caminho.read_text(encoding='utf-8')
    arvore = ast.parse(codigo, filename=str(caminho))
    funcoes = [n for n in arvore.body if isinstance(n, ast.FunctionDef) and n.name == 'mandelbrot']
    if len(funcoes) != 1:
        raise ValueError('Referencia deve conter exatamente uma funcao mandelbrot().')
    bloco = ast.Module(body=funcoes, type_ignores=[])
    ast.fix_missing_locations(bloco)
    namespace = {'np': np}
    exec(compile(bloco, str(caminho), 'exec'), namespace, namespace)
    return namespace['mandelbrot']


def calcular_professor(funcao: Callable, caso: Caso) -> np.ndarray:
    argumentos = (caso.real_min, caso.real_max, caso.imag_min, caso.imag_max,
                  WIDTH, HEIGHT, caso.iteracoes)
    assinatura = inspect.signature(funcao)
    if len(assinatura.parameters) != 7:
        raise ValueError(f'Assinatura da referência mudou: {assinatura}')
    resultado = np.asarray(funcao(*argumentos))
    if resultado.shape != (HEIGHT, WIDTH):
        raise ValueError(f'Referencia retornou matriz {resultado.shape}, esperado {(HEIGHT, WIDTH)}')
    if not np.issubdtype(resultado.dtype, np.integer):
        raise ValueError('Matriz da referência não contém contagens inteiras.')
    return resultado


def comparar(ref: np.ndarray, teste: np.ndarray) -> dict:
    """Compara valores brutos em faixas, com subtracao em int64."""
    diferentes = ate_um = acima_um = maior = 0
    linhas_divergentes = 0
    exemplos = []
    for y0 in range(0, HEIGHT, 128):
        y1 = min(y0 + 128, HEIGHT)
        aa = np.asarray(ref[y0:y1], dtype=np.int64)
        bb = np.asarray(teste[y0:y1], dtype=np.int64)
        delta = np.abs(aa - bb)
        mascara = delta != 0
        n = int(np.count_nonzero(mascara))
        if n:
            diferentes += n
            linhas_divergentes += int(np.count_nonzero(mascara.any(axis=1)))
            ate_um += int(np.count_nonzero((delta == 1)))
            acima_um += int(np.count_nonzero(delta > 1))
            maior = max(maior, int(delta.max()))
            if len(exemplos) < 5:
                ys, xs = np.nonzero(mascara)
                for j in range(min(len(ys), 5 - len(exemplos))):
                    ly, x = int(ys[j]), int(xs[j])
                    exemplos.append((y0 + ly, x, int(aa[ly, x]), int(bb[ly, x])))
    percentual = 100.0 * diferentes / (WIDTH * HEIGHT)
    return dict(diferentes=diferentes, percentual=percentual, ate_1=ate_um,
                acima_1=acima_um, maior_diferenca=maior,
                linhas_divergentes=linhas_divergentes, exemplos=exemplos,
                identico=diferentes == 0,
                dentro_limites=(percentual <= LIMITE_PERCENTUAL and maior <= LIMITE_DIFERENCA))


def descobrir_cuda(pasta: Path, caso: str) -> list[Path]:
    return sorted(pasta.glob(f'cuda*_{caso}_{WIDTH}.bin'))


def eh_sem_fma(caminho: Path) -> bool:
    return caminho.name.startswith('cuda-sem-fma')


def nome_relativo(caminho: Path) -> str:
    try:
        return caminho.resolve().relative_to(RAIZ.resolve()).as_posix()
    except ValueError:
        return str(caminho.resolve())


def fmt(m: dict) -> str:
    return (f"{m['diferentes']:,} pixels ({m['percentual']:.6f}%), "
            f"diferença máxima {m['maior_diferenca']}")


def linha_markdown(rotulo: str, m: dict, exigir_identidade: bool = False) -> str:
    situacao = 'IDÊNTICO' if m['identico'] else ('DENTRO DOS LIMITES' if m['dentro_limites'] else 'FORA DOS LIMITES')
    if exigir_identidade and not m['identico']:
        situacao = 'DIVERGENTE (exige igualdade)'
    return (f"| {rotulo} | {m['diferentes']} | {m['percentual']:.6f}% | "
            f"{m['maior_diferenca']} | {situacao} |")


def executar(args) -> int:
    casos = casos_oficiais()
    global WIDTH, HEIGHT
    if args.res < 2:
        raise ValueError("--res precisa ser maior ou igual a 2.")
    WIDTH = HEIGHT = args.res
    escolhidos = list(casos) if args.caso == 'ambos' else [args.caso]
    if (args.cuda or args.sequencial) and len(escolhidos) != 1:
        raise ValueError('--cuda e --sequencial exigem --caso padrao ou zoom.')
    if args.cuda and args.somente_sequencial:
        raise ValueError('--cuda e --somente-sequencial são mutuamente exclusivos.')

    def caminhos(chave):
        seq = args.sequencial or args.ref_dir / f'sequencial_{chave}_{WIDTH}.bin'
        cudas = [] if args.somente_sequencial else (args.cuda or descobrir_cuda(args.ref_dir, chave))
        return seq, cudas

    if args.listar:
        for chave in escolhidos:
            seq, cudas = caminhos(chave)
            print(f'[{chave}] sequencial: {seq}')
            for p in cudas:
                print(f'  CUDA: {p}')
        return 0

    destino = args.saida or RESULTADOS / 'validacao_referencia_professor.md'
    if destino.exists() and not args.substituir:
        raise FileExistsError(f'{destino} já existe. Escolha outro caminho com --saida.')
    fonte = Path(args.professor).resolve()
    fn = carregar_funcao_professor(fonte)
    despacho = opt_func_info(func_name="multiply").get("multiply", {}).get("DDD", {})
    texto = [
        '# Validação binária da Etapa 3', '',
        f'- Referência Python: {fonte.name} (SHA-256 `{sha256(fonte)}`).',
        f'- Python {platform.python_version()}, NumPy {np.__version__}.',
        f'- Despacho NumPy complex128: {despacho.get("current", "não informado")}.',
        f'- Matriz: {WIDTH} × {HEIGHT}, int32 little-endian, row-major.',
        '- Escapes usam índice de base zero. Pontos que atingem o limite sem escapar recebem MAX_ITER.',
        '- Critério externo: comparação bruta, até 0,01% de divergências e diferença máxima de uma iteração.',
        '- Critério interno da baseline: igualdade exata com o sequencial.',
        '- Arquivos com prefixo cuda-sem-fma são diagnósticos e não entram no veredito.', '',
    ]
    falha = False
    for chave in escolhidos:
        caso = casos[chave]
        seq_path, cuda_paths = caminhos(chave)
        if not args.somente_sequencial and not any(
            path.resolve() != seq_path.resolve() and not eh_sem_fma(path) for path in cuda_paths
        ):
            raise ValueError(f'Inclua ao menos uma matriz CUDA da baseline para {chave}. '
                             'Use --cuda ou --ref-dir.')
        seq = carregar_binario(seq_path)
        if any(path.resolve() == seq_path.resolve() for path in cuda_paths):
            raise ValueError(f'A matriz serial foi passada também como CUDA para {chave}.')
        matrizes = [(path, carregar_binario(path)) for path in cuda_paths]
        print(f'[{caso.nome}] calculando referência Python...', flush=True)
        professor = calcular_professor(fn, caso)
        texto += [f'## {caso.nome}', '',
                  '| Arquivo | Pixels divergentes | % divergente | Diferença máxima | Situação |',
                  '|---|---:|---:|---:|---|']
        identificacao = []
        for path, matriz in [(seq_path, seq), *matrizes]:
            bruto = comparar(professor, matriz)
            diagnostico = path != seq_path and eh_sem_fma(path)
            rotulo = path.name + (' (sem FMA)' if diagnostico else '')
            texto.append(linha_markdown(f'{rotulo} × Python', bruto))
            print(f'  {rotulo} × Python: {fmt(bruto)}')
            if not diagnostico:
                falha |= not bruto['dentro_limites']
            if path != seq_path:
                interno = comparar(seq, matriz)
                texto.append(linha_markdown(f'{rotulo} × sequencial', interno, exigir_identidade=not diagnostico))
                if not diagnostico:
                    falha |= not interno['identico']
            detalhes = ", ".join(f"(y={y}, x={x}: Python={a}, arquivo={b})"
                                 for y, x, a, b in bruto['exemplos'])
            identificacao.append(f'- {nome_relativo(path.resolve())}: SHA-256 `{sha256(path)}`'
                                 + (f'. Exemplos: {detalhes}.' if detalhes else '.'))
        texto += ['', *identificacao, '']
        del professor, seq, matrizes
    estado = 'REPROVADO' if falha else 'DENTRO DOS LIMITES NUMÉRICOS'
    texto += [f'**{estado}**', '',
              'Divergências aceitas pela tolerância ainda requerem justificativa técnica.', '']
    destino.parent.mkdir(parents=True, exist_ok=True)
    with destino.open('w' if args.substituir else 'x', encoding='utf-8') as arquivo:
        arquivo.write('\n'.join(texto))
    print(f'{estado} — registro: {destino}')
    return int(falha)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--caso', choices=('ambos', 'padrao', 'zoom'), default='ambos')
    ap.add_argument('--cuda', action='append', type=Path, help='Matriz CUDA; pode repetir (exige --caso)')
    ap.add_argument('--sequencial', type=Path, help='Matriz serial explícita (exige --caso)')
    ap.add_argument('--ref-dir', type=Path, default=REF, help='Pasta com as matrizes do benchmark')
    ap.add_argument('--res', type=int, default=4096, help='Lado das matrizes (oficial: 4096; outros só para teste)')
    ap.add_argument('--professor', default=str(PROFESSOR), help='Caminho de gera_mandelbrot.py')
    ap.add_argument('--saida', type=Path, help='Caminho do registro Markdown da validação')
    ap.add_argument('--substituir', action='store_true', help='Autoriza sobrescrever o relatório existente')
    ap.add_argument('--somente-sequencial', action='store_true', help='Analisa só o sequencial C contra o professor')
    ap.add_argument('--listar', action='store_true', help='Lista matrizes disponíveis sem calcular a referência')
    args = ap.parse_args()
    try:
        return executar(args)
    except (OSError, ValueError, RuntimeError, MemoryError) as erro:
        print(f'ERRO: {erro}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())