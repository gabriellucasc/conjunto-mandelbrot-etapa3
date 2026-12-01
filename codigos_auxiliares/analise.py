#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DEC107 - Etapa 3 (CUDA): análise dos benchmarks, tabelas e gráficos.

Lê o CSV do benchmark.py (uma linha por processo) e os perfis por SM:
  resultados/resultados_consolidados.csv
  <nome-do-CSV>.dados/perfil/*_sms.csv (experimentos com --perfil)
  resultados/referencias/*.csv          (resumos da Etapa 1 OpenMP e Etapa 2 MPI)

Exemplos a partir da raiz do projeto:
  python codigos_auxiliares/analise.py
  python codigos_auxiliares/analise.py --csv output/smoke/smoke_resultados.csv
  python codigos_auxiliares/analise.py --somente-tabelas

Saídas, uma por item do modelo do relatório:
  tempos_{caso}            tempo do kernel, transferências e total (padrão e zoom)
  blocos_{caso}            desempenho por configuração de bloco; melhor configuração
  paradigmas_{caso}        speedup/eficiência x sequencial, OpenMP (Etapa 1) e MPI (Etapa 2)
  mitigacao_{caso}         divergência (eficiência SIMT) e FBC com e sem mitigação
  rodada_{caso}            kernel realocacao: efeito do intervalo entre realocações
  perfil_sms_{caso}        tempo e trabalho por SM (base do FBC)
  strong_*_{caso}          escalabilidade forte usando K SMs
  fraca_tamanho / weak     escalabilidade fraca e parcela da transferência
  transferencia            pinned x paginável, com e sem sobreposição
  fma                      divergências da variante sem FMA

Usa matplotlib para os gráficos. Não executa benchmarks e não inventa
resultados ausentes: cada gráfico só é gerado se houver dados para ele.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
CSV_OFICIAL = RAIZ / 'resultados' / 'resultados_consolidados.csv'
PASTA_REFS = RAIZ / 'resultados' / 'referencias'
CASOS = {'padrao': 'Região padrão', 'zoom': 'Zoom (cavalos-marinhos)'}
KERNELS = {'pixel': 'pixel (1 thread/pixel)', 'dinamico': 'dinâmico (fila de ladrilhos)',
           'realocacao': 'realocação de lanes'}
CORES = {'pixel': '#d62728', 'dinamico': '#1f77b4', 'realocacao': '#2ca02c'}
MARCAS = {'pixel': 's', 'dinamico': 'o', 'realocacao': '^'}
ORDEM_BLOCOS = ['8x8', '16x8', '16x16', '32x4', '32x8', '8x32', '32x16', '32x32', '64x4', '128x2', '256x1']
CHAVES = ('experimento', 'caso', 'width', 'height', 'max_iter', 'versao', 'kernel', 'bloco',
          'rodada_iter', 'faixas', 'sobreposicao', 'sms_alvo', 'memoria_host')
INTEIROS = ('width', 'height', 'max_iter', 'rodada_iter', 'faixas', 'sobreposicao', 'sms_alvo',
            'rodada', 'repeticoes', 'sms', 'sms_usados', 'registradores_thread', 'blocos_ativos_sm',
            'pixels_divergentes', 'diferenca_maxima', 'grade_x', 'grade_y')
REAIS = ('tempo_h2d_s', 'tempo_kernel_s', 'tempo_d2h_s', 'tempo_total_s', 'tempo_sobreposto_s',
         'tempo_kernel_min_s', 'tempo_total_min_s', 'tempo_escrita_s', 'tempo_setup_s',
         'trabalho_total', 'iteracoes_por_s', 'eficiencia_simt', 'passos_warp', 'ocupacao_teorica',
         'perfil_tempo_kernel_s', 'fbc_sm_tempo', 'fbc_sm_trabalho', 'fbc_bloco_tempo',
         'percentual_divergente', 'memoria_local_bytes')
NAN = float('nan')


# ---------------------------------------------------------------- utilitários

def inteiro(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


def real(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


def ok(v):
    return isinstance(v, (int, float)) and math.isfinite(v)


def mediana(valores):
    vs = [v for v in valores if ok(v)]
    return statistics.median(vs) if vs else NAN


def razao(a, b):
    return a / b if ok(a) and ok(b) and b > 0 else NAN


def agrupar(linhas, chaves):
    grupos = {}
    for r in linhas:
        grupos.setdefault(tuple(r[c] for c in chaves), []).append(r)
    return grupos


def gravar(linhas, caminho, colunas=None):
    if not linhas:
        return False
    colunas = colunas or list(linhas[0].keys())
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction='ignore')
        w.writeheader()
        for r in linhas:
            w.writerow({c: (f'{r[c]:.9g}' if isinstance(r.get(c), float) and ok(r[c])
                            else ('' if isinstance(r.get(c), float) else r.get(c, ''))) for c in colunas})
    return True


def salvar(fig, pasta, nome):
    if pasta is None:  # --somente-tabelas
        plt.close(fig)
        return 0
    pasta.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    with (pasta / nome).open('xb') as f:
        fig.savefig(f, format='png', dpi=150)
    plt.close(fig)
    return 1


def ordem_bloco(b):
    return (ORDEM_BLOCOS.index(b) if b in ORDEM_BLOCOS else len(ORDEM_BLOCOS), b)


# ---------------------------------------------------------------- leitura

def ler_dados(caminho, permitir_invalidos):
    if not caminho.is_file():
        raise FileNotFoundError(f'CSV não encontrado: {caminho}. Execute benchmark.py primeiro.')
    with caminho.open(encoding='utf-8', newline='') as f:
        leitor = csv.DictReader(f)
        obrigatorias = set(CHAVES) | {'run_id', 'fase', 'rodada', 'hash_ok', 'config_ok',
                                      'tempo_kernel_s', 'tempo_total_s', 'perfil_csv'}
        faltando = sorted(obrigatorias - set(leitor.fieldnames or []))
        if faltando:
            raise ValueError(f'CSV incompatível com o benchmark.py da Etapa 3. Faltam: {faltando}')
        linhas = list(leitor)
        coleta_atual = 'estado' in leitor.fieldnames
    if not linhas:
        raise ValueError('CSV está vazio; não há medições para analisar.')
    if any(None in r or None in r.values() for r in linhas):
        raise ValueError('CSV contém registro truncado.')
    ids = [r['run_id'] for r in linhas]
    if len(set(ids)) != len(ids):
        raise ValueError('CSV contém run_id duplicado: verifique se o benchmark foi retomado corretamente.')
    if coleta_atual:
        if any(r['estado'] not in ('medido', 'inviavel') for r in linhas):
            raise ValueError('CSV contém estado de execução desconhecido.')
        dados = caminho.with_suffix('.dados')
        plano = dados / 'plano.json'
        completa = plano.is_file() and (dados / 'concluido').is_file()
        if completa:
            planejadas = json.loads(plano.read_text(encoding='utf-8'))['jobs']
            completa = set(ids) == set(planejadas) and len(ids) == len(planejadas)
        if not completa:
            if not permitir_invalidos:
                raise ValueError('Coleta incompleta: confira plano.json, concluido e as linhas do CSV.')
            print('Análise diagnóstica de coleta incompleta.', file=sys.stderr)
    puladas = [r for r in linhas if r.get('estado') == 'inviavel']
    if puladas:
        print(f'{len(puladas)} configurações inviáveis no CSV, com o motivo registrado.')
    linhas = [r for r in linhas if r.get('estado', 'medido') != 'inviavel']
    for r in linhas:
        for c in INTEIROS:
            if c in r:
                r[c] = inteiro(r[c])
        for c in REAIS:
            if c in r:
                r[c] = real(r[c])
        r['hash_ok'] = str(r['hash_ok']).strip().lower() == 'true'
        r['config_ok'] = str(r['config_ok']).strip().lower() == 'true'
        # Na variante FMA a divergência é o objeto do experimento.
        r['valida'] = r['config_ok'] and (r['hash_ok'] or r['versao'] in ('cuda-sem-fma', 'cuda-fma'))
    ruins = [r for r in linhas if not r['valida']]
    if ruins and not permitir_invalidos:
        raise ValueError(f'{len(ruins)} execução(ões) sem hash/configuração válidos. Corrija o benchmark '
                         'antes de gerar gráficos oficiais; use --permitir-invalidos só para diagnóstico.')
    if ruins:
        print(f'AVISO: removendo {len(ruins)} execução(ões) inválidas da análise.', file=sys.stderr)
    linhas = [r for r in linhas if r['valida']]
    if not linhas:
        raise ValueError('Nenhuma medição válida para analisar.')
    if any(not ok(r[c]) or r[c] <= 0 for r in linhas for c in ('tempo_total_s', 'tempo_kernel_s')):
        raise ValueError('Tempos de kernel e total precisam ser positivos e finitos.')
    return linhas


def baselines(linhas):
    seq = [r for r in linhas if r['versao'] == 'sequencial']
    if not seq:
        raise ValueError('Nenhuma referência sequencial no CSV.')
    saida = []
    for (caso, w, mi), rs in sorted(agrupar(seq, ('caso', 'width', 'max_iter')).items()):
        t = [r['tempo_total_s'] for r in rs]
        antes = mediana([r['tempo_total_s'] for r in rs if r['fase'] == 'baseline_ini'])
        depois = mediana([r['tempo_total_s'] for r in rs if r['fase'] == 'baseline_fim'])
        saida.append(dict(caso=caso, width=w, max_iter=mi, n=len(rs), t_seq_s=mediana(t),
                          t_seq_min_s=min(t), t_seq_max_s=max(t),
                          escrita_seq_s=mediana([r['tempo_escrita_s'] for r in rs]),
                          antes_s=antes, depois_s=depois,
                          deriva_pct=100 * (depois / antes - 1) if ok(antes) and antes > 0 and ok(depois) else NAN))
    return saida


MEDIANAS = ['tempo_h2d_s', 'tempo_kernel_s', 'tempo_d2h_s', 'tempo_total_s', 'tempo_sobreposto_s',
            'tempo_escrita_s', 'iteracoes_por_s', 'eficiencia_simt', 'passos_warp',
            'perfil_tempo_kernel_s', 'fbc_sm_tempo', 'fbc_sm_trabalho', 'fbc_bloco_tempo']
PRIMEIROS = ['registradores_thread', 'memoria_local_bytes', 'blocos_ativos_sm', 'ocupacao_teorica',
             'grade_x', 'grade_y', 'sms', 'sms_usados', 'gpu', 'trabalho_total',
             'pixels_divergentes', 'percentual_divergente', 'diferenca_maxima', 'hash_ok']


def resumir(linhas, bases):
    tseq = {(b['caso'], b['width'], b['max_iter']): b['t_seq_s'] for b in bases}
    resumo = []
    for chave, rs in agrupar([r for r in linhas if r['versao'] != 'sequencial'], CHAVES).items():
        rs = sorted(rs, key=lambda r: r['rodada'])
        d = dict(zip(CHAVES, chave))
        d['n'] = len(rs)
        for c in MEDIANAS:
            d[c] = mediana([r[c] for r in rs])
        for c in PRIMEIROS:
            d[c] = rs[0][c]
        tt = [r['tempo_total_s'] for r in rs]
        tk = [r['tempo_kernel_s'] for r in rs]
        d['t_total_min_s'], d['t_total_max_s'] = min(tt), max(tt)
        d['t_kernel_min_s'], d['t_kernel_max_s'] = min(tk), max(tk)
        d['cv_total_pct'] = (100 * statistics.stdev(tt) / statistics.mean(tt)) if len(tt) > 1 else 0.0
        d['perfil_csv'] = next((r['perfil_csv'] for r in rs if r['perfil_csv']), '')
        d['t_seq_s'] = tseq.get((d['caso'], d['width'], d['max_iter']), NAN)
        d['speedup_total'] = razao(d['t_seq_s'], d['tempo_total_s'])
        d['speedup_kernel'] = razao(d['t_seq_s'], d['tempo_kernel_s'])
        # Denominador da eficiência: SMs que podem trabalhar (todos, ou K com --sms).
        d['eficiencia_pct'] = 100 * razao(d['speedup_total'], d['sms_alvo'])
        d['transferencia_pct'] = 100 * razao(d['tempo_h2d_s'] + d['tempo_d2h_s'], d['tempo_total_s'])
        d['nao_kernel_pct'] = 100 * razao(d['tempo_total_s'] - d['tempo_kernel_s'], d['tempo_total_s'])
        d['banda_d2h_gbs'] = razao(d['width'] * d['height'] * 4 / 1e9, d['tempo_d2h_s'])
        resumo.append(d)
    return resumo


def filtrar(resumo, **criterios):
    saida = []
    for d in resumo:
        if all((d[k] in v) if isinstance(v, (set, tuple, list)) else d[k] == v
               for k, v in criterios.items()):
            saida.append(d)
    return saida


def res_base(linhas):
    ws = [r['width'] for r in linhas if r['fase'] == 'baseline_ini']
    return min(ws) if ws else min(r['width'] for r in linhas)


# ---------------------------------------------------------------- experimentos

def blocos(resumo, caso, res, pasta_t, pasta_g):
    d = sorted(filtrar(resumo, experimento='blocos', caso=caso, width=res), key=lambda x: ordem_bloco(x['bloco']))
    if not d:
        return 0, None
    melhor = min(d, key=lambda x: x['tempo_kernel_s'])
    tabela = [dict(caso=caso, bloco=x['bloco'], threads=eval_threads(x['bloco']),
                   t_kernel_s=x['tempo_kernel_s'], t_kernel_min_s=x['t_kernel_min_s'],
                   t_kernel_max_s=x['t_kernel_max_s'], t_total_s=x['tempo_total_s'],
                   ocupacao_teorica=x['ocupacao_teorica'], blocos_ativos_sm=x['blocos_ativos_sm'],
                   registradores_thread=x['registradores_thread'], eficiencia_simt=x['eficiencia_simt'],
                   speedup_kernel=x['speedup_kernel'], speedup_total=x['speedup_total'],
                   melhor=x is melhor, n=x['n']) for x in d]
    gravar(tabela, pasta_t / f'blocos_{caso}.csv')
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = range(len(d))
    cores = ['#2ca02c' if x is melhor else '#7f7f7f' for x in d]
    ax.barh(list(y), [x['tempo_kernel_s'] * 1e3 for x in d], color=cores,
            xerr=[[1e3 * (x['tempo_kernel_s'] - x['t_kernel_min_s']) for x in d],
                  [1e3 * (x['t_kernel_max_s'] - x['tempo_kernel_s']) for x in d]], capsize=3)
    for i, x in enumerate(d):
        ax.text(x['tempo_kernel_s'] * 1e3, i, f"  ocup. {100 * x['ocupacao_teorica']:.0f}%, "
                f"SIMT {100 * x['eficiencia_simt']:.0f}%", va='center', fontsize=7)
    ax.set_xlim(0, 1.45 * max(x['t_kernel_max_s'] for x in d) * 1e3)  # espaço para as anotações
    ax.set_yticks(list(y))
    ax.set_yticklabels([x['bloco'] for x in d])
    ax.invert_yaxis()
    ax.set_xlabel('Tempo do kernel (ms), mediana; barras = mín./máx. entre processos')
    ax.set_ylabel('Bloco (BX×BY)')
    ax.set_title(f'Kernel pixel por configuração de bloco — {CASOS[caso]}, {res}²')
    ax.grid(axis='x', alpha=.25)
    return salvar(fig, pasta_g, f'blocos_{caso}.png'), melhor


def eval_threads(bloco):
    bx, by = (int(v) for v in bloco.split('x'))
    return bx * by


def tempos(resumo, caso, res, melhor_bloco, pasta_t, pasta_g):
    """Decomposição H2D / kernel / D2H / escrita, sem faixas."""
    itens = []
    if melhor_bloco:
        itens.append((f"pixel {melhor_bloco['bloco']} (melhor bloco)", melhor_bloco))
    for k in KERNELS:
        for x in filtrar(resumo, experimento='mitigacao', caso=caso, width=res, kernel=k):
            if x['rodada_iter'] in (0, 32):
                itens.append((f"{k} {x['bloco']}", x))
    if not itens:
        return 0
    tabela = [dict(caso=caso, configuracao=n, t_h2d_s=x['tempo_h2d_s'], t_kernel_s=x['tempo_kernel_s'],
                   t_d2h_s=x['tempo_d2h_s'], t_total_s=x['tempo_total_s'], t_escrita_s=x['tempo_escrita_s'],
                   transferencia_pct=x['transferencia_pct'], t_seq_s=x['t_seq_s'],
                   speedup_total=x['speedup_total'], speedup_kernel=x['speedup_kernel'])
              for n, x in itens]
    gravar(tabela, pasta_t / f'tempos_{caso}.csv')
    fig, ax = plt.subplots(figsize=(8, 0.9 + 0.6 * len(itens)))
    esquerda = [0.0] * len(itens)
    for campo, rotulo, cor in (('tempo_h2d_s', 'H2D (parâmetros)', '#9467bd'),
                               ('tempo_kernel_s', 'kernel', '#1f77b4'),
                               ('tempo_d2h_s', 'D2H (matriz)', '#ff7f0e'),
                               ('tempo_escrita_s', 'escrita em disco (à parte)', '#bbbbbb')):
        v = [x[campo] * 1e3 if ok(x[campo]) else 0 for _, x in itens]
        ax.barh(range(len(itens)), v, left=esquerda, color=cor, label=rotulo)
        esquerda = [a + b for a, b in zip(esquerda, v)]
    ax.set_yticks(range(len(itens)))
    ax.set_yticklabels([n for n, _ in itens])
    ax.invert_yaxis()
    ax.set_xlabel('Tempo (ms), mediana')
    ax.set_title(f'Decomposição do tempo — {CASOS[caso]}, {res}²')
    ax.legend(fontsize=7, loc='lower right')
    ax.grid(axis='x', alpha=.25)
    return salvar(fig, pasta_g, f'tempos_{caso}.png')


def mitigacao(resumo, caso, res, pasta_t, pasta_g):
    d = [x for x in filtrar(resumo, experimento='mitigacao', caso=caso, width=res)]
    if not d:
        return 0
    principais = {x['kernel']: x for x in d if x['rodada_iter'] in (0, 32)}
    base = principais.get('pixel')
    tabela = []
    for x in sorted(d, key=lambda x: (list(KERNELS).index(x['kernel']), x['rodada_iter'])):
        tabela.append(dict(caso=caso, kernel=x['kernel'], bloco=x['bloco'], rodada_iter=x['rodada_iter'] or '',
                           t_kernel_s=x['tempo_kernel_s'], t_total_s=x['tempo_total_s'],
                           ganho_vs_pixel=razao(base['tempo_kernel_s'], x['tempo_kernel_s']) if base else NAN,
                           eficiencia_simt=x['eficiencia_simt'], fbc_sm_tempo=x['fbc_sm_tempo'],
                           fbc_sm_trabalho=x['fbc_sm_trabalho'], fbc_bloco_tempo=x['fbc_bloco_tempo'],
                           sms_usados=x['sms_usados'], registradores_thread=x['registradores_thread'],
                           ocupacao_teorica=x['ocupacao_teorica'], n=x['n']))
    gravar(tabela, pasta_t / f'mitigacao_{caso}.csv')
    n = 0
    ks = [k for k in KERNELS if k in principais]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, campo, escala, titulo in ((axs[0], 'tempo_kernel_s', 1e3, 'Tempo do kernel (ms)'),
                                      (axs[1], 'eficiencia_simt', 100, 'Eficiência SIMT (%)'),
                                      (axs[2], 'fbc_sm_tempo', 1, 'FBC entre SMs (tempo)')):
        v = [principais[k][campo] * escala if ok(principais[k][campo]) else 0 for k in ks]
        ax.bar(range(len(ks)), v, color=[CORES[k] for k in ks])
        for i, val in enumerate(v):
            ax.text(i, val, f'{val:.3g}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(ks)
        ax.set_title(titulo, fontsize=10)
        ax.grid(axis='y', alpha=.25)
    axs[1].set_ylim(0, 105)
    axs[2].set_ylim(0, 1.05)
    fig.suptitle(f'Divergência de warps e balanceamento — {CASOS[caso]}, {res}²')
    n += salvar(fig, pasta_g, f'mitigacao_{caso}.png')
    rod = sorted([x for x in d if x['kernel'] == 'realocacao'], key=lambda x: x['rodada_iter'])
    if len(rod) > 1:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        xs = [x['rodada_iter'] for x in rod]
        ax.plot(xs, [x['tempo_kernel_s'] * 1e3 for x in rod], 'o-', color=CORES['realocacao'],
                label='realocação: tempo do kernel')
        if base:
            ax.axhline(base['tempo_kernel_s'] * 1e3, ls='--', color=CORES['pixel'], label='pixel (sem mitigação)')
        ax.set_xscale('log', base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in xs])
        ax.set_xlabel('Iterações por rodada (--rodada)')
        ax.set_ylabel('Tempo do kernel (ms)')
        ax2 = ax.twinx()
        ax2.plot(xs, [100 * x['eficiencia_simt'] for x in rod], 's:', color='gray', label='eficiência SIMT')
        ax2.set_ylabel('Eficiência SIMT (%)')
        ax2.set_ylim(0, 105)
        linhas1, rot1 = ax.get_legend_handles_labels()
        linhas2, rot2 = ax2.get_legend_handles_labels()
        ax.legend(linhas1 + linhas2, rot1 + rot2, fontsize=8, loc='lower right')
        ax.set_title(f'Realocação: intervalo entre realocações — {CASOS[caso]}')
        ax.grid(alpha=.25)
        n += salvar(fig, pasta_g, f'rodada_{caso}.png')
    n += perfil_sms(principais, caso, pasta_g, f'perfil_sms_{caso}.png',
                    f'Atividade por SM — {CASOS[caso]}, {res}² (execução instrumentada)')
    return n


def ler_perfil(caminho):
    if not caminho:
        return []
    p = Path(caminho)
    p = p if p.is_absolute() else RAIZ / p
    if not p.is_file():
        print(f'AVISO: perfil ausente: {p}', file=sys.stderr)
        return []
    with p.open(encoding='utf-8', newline='') as f:
        return [{k: real(v) for k, v in r.items()} for r in csv.DictReader(f)]


def perfil_sms(por_kernel, caso, pasta_g, nome, titulo):
    series = [(k, ler_perfil(x['perfil_csv'])) for k, x in por_kernel.items() if x['perfil_csv']]
    series = [(k, s) for k, s in series if s]
    if not series:
        return 0
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, s in series:
        sm = [int(r['sm']) for r in s]
        axs[0].plot(sm, [r['tempo_s'] * 1e3 for r in s], MARCAS.get(k, 'o') + '-', ms=3,
                    color=CORES.get(k), label=k)
        axs[1].plot(sm, [r['trabalho'] / 1e6 for r in s], MARCAS.get(k, 'o') + '-', ms=3,
                    color=CORES.get(k), label=k)
    axs[0].set_ylabel('Tempo de atividade do SM (ms)')
    axs[1].set_ylabel('Iterações executadas no SM (milhões)')
    for ax in axs:
        ax.set_xlabel('SM (%smid)')
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.suptitle(titulo)
    return salvar(fig, pasta_g, nome)


def forte(resumo, caso, res, pasta_t, pasta_g):
    d = filtrar(resumo, experimento='forte', caso=caso, width=res)
    if not d:
        return 0
    tabela, series = [], {}
    for k, xs in agrupar(d, ('kernel',)).items():
        xs = sorted(xs, key=lambda x: x['sms_alvo'])
        um = next((x for x in xs if x['sms_alvo'] == 1), None)
        for x in xs:
            x['speedup_k'] = razao(um['tempo_kernel_s'], x['tempo_kernel_s']) if um else NAN
            x['eficiencia_k_pct'] = 100 * razao(x['speedup_k'], x['sms_alvo'])
            tabela.append(dict(caso=caso, kernel=k[0], sms=x['sms_alvo'], faixas=x['faixas'],
                               t_kernel_s=x['tempo_kernel_s'], t_total_s=x['tempo_total_s'],
                               speedup_vs_1sm=x['speedup_k'], eficiencia_vs_1sm_pct=x['eficiencia_k_pct'],
                               speedup_vs_seq=x['speedup_total'], eficiencia_vs_seq_pct=x['eficiencia_pct'],
                               fbc_sm_tempo=x['fbc_sm_tempo'], fbc_sm_trabalho=x['fbc_sm_trabalho'],
                               sms_usados=x['sms_usados'], n=x['n']))
        series[k[0]] = xs
    gravar(tabela, pasta_t / f'strong_{caso}.csv')
    n = 0
    ks = sorted({x['sms_alvo'] for x in d})
    for metrica in ('tempo', 'speedup', 'eficiencia', 'fbc'):
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for k, xs in series.items():
            sm = [x['sms_alvo'] for x in xs]
            if metrica == 'tempo':
                ax.plot(sm, [x['tempo_kernel_s'] for x in xs], MARCAS[k] + '-', color=CORES[k], label=f'{k}: kernel')
                ax.plot(sm, [x['tempo_total_s'] for x in xs], MARCAS[k] + ':', color=CORES[k], alpha=.6,
                        label=f'{k}: total (com transferências)')
            elif metrica == 'speedup':
                ax.plot(sm, [x['speedup_k'] for x in xs], MARCAS[k] + '-', color=CORES[k], label=k)
            elif metrica == 'eficiencia':
                ax.plot(sm, [x['eficiencia_k_pct'] for x in xs], MARCAS[k] + '-', color=CORES[k], label=k)
            else:
                ax.plot(sm, [x['fbc_sm_tempo'] for x in xs], MARCAS[k] + '-', color=CORES[k], label=f'{k}: tempo')
                ax.plot(sm, [x['fbc_sm_trabalho'] for x in xs], MARCAS[k] + ':', color=CORES[k],
                        label=f'{k}: trabalho')
        if metrica == 'tempo':
            ax.set_yscale('log')
            ax.set_ylabel('Tempo (s), mediana')
        elif metrica == 'speedup':
            ax.plot([1, max(ks)], [1, max(ks)], 'k--', label='ideal: S = K')
            ax.set_ylabel('Speedup em relação a 1 SM-alvo (tempo do kernel)')
        elif metrica == 'eficiencia':
            ax.axhline(100, ls='--', color='black', label='ideal: 100%')
            ax.set_ylabel('Eficiência = S / K (%)')
        else:
            ax.set_ylim(0, 1.05)
            ax.set_ylabel('FBC = (Tmax − Tmin) / Tmax entre SMs')
        ax.set_xlabel('SMs-alvo (K)')
        ax.set_xticks(ks)
        ax.set_title(f'Escalabilidade forte, {metrica} — {CASOS[caso]}, {res}²')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        n += salvar(fig, pasta_g, f'strong_{metrica}_{caso}.png')
    return n


def fraca(resumo, pasta_t, pasta_g):
    n = 0
    tam = sorted(filtrar(resumo, experimento='fraca', kernel='pixel'), key=lambda x: x['width'])
    if tam:
        tabela = [dict(width=x['width'], megapixels=x['width'] * x['height'] / 1e6, faixas=x['faixas'],
                       t_h2d_s=x['tempo_h2d_s'], t_kernel_s=x['tempo_kernel_s'], t_d2h_s=x['tempo_d2h_s'],
                       t_total_s=x['tempo_total_s'], t_sobreposto_s=x['tempo_sobreposto_s'],
                       transferencia_pct=x['transferencia_pct'], nao_kernel_pct=x['nao_kernel_pct'],
                       iteracoes_por_s=x['iteracoes_por_s'], t_seq_s=x['t_seq_s'],
                       speedup_total=x['speedup_total']) for x in tam]
        gravar(tabela, pasta_t / 'fraca_tamanho.csv')
        mp = [t['megapixels'] for t in tabela]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        axs[0].plot(mp, [t['t_kernel_s'] for t in tabela], 'o-', label='kernel')
        axs[0].plot(mp, [t['t_total_s'] for t in tabela], 's-', label='total')
        axs[0].plot(mp, [t['t_d2h_s'] for t in tabela], '^-', label='D2H (soma das faixas)')
        axs[0].set_xscale('log')
        axs[0].set_yscale('log')
        axs[0].set_ylabel('Tempo (s)')
        axs[0].set_title('Tempo × tamanho (GPU inteira)')
        axs[1].plot(mp, [t['transferencia_pct'] for t in tabela], 'o-', label='(H2D + D2H) / total')
        axs[1].plot(mp, [t['nao_kernel_pct'] for t in tabela], 's--', label='(total − kernel) / total')
        axs[1].set_xscale('log')
        axs[1].set_ylim(bottom=0)
        axs[1].set_ylabel('Razão sobre o tempo total (%)')
        axs[1].set_title('Transferências e intervalo fora do kernel')
        for ax in axs:
            ax.set_xlabel('Megapixels')
            ax.set_xticks(mp)
            ax.set_xticklabels([f"{x['width']}²" for x in tam])
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        n += salvar(fig, pasta_g, 'fraca_tamanho.png')
    weak = sorted(filtrar(resumo, experimento='fraca', kernel='dinamico'), key=lambda x: x['sms_alvo'])
    um = next((x for x in weak if x['sms_alvo'] == 1), None)
    if weak and um:
        tabela = [dict(sms=x['sms_alvo'], width=x['width'], pixels_por_sm=x['width'] * x['height'] / x['sms_alvo'],
                       trabalho_por_sm=x['trabalho_total'] / x['sms_alvo'] if ok(x['trabalho_total']) else NAN,
                       t_kernel_s=x['tempo_kernel_s'], t_total_s=x['tempo_total_s'],
                       eficiencia_fraca_pct=100 * razao(um['tempo_kernel_s'], x['tempo_kernel_s']),
                       eficiencia_fraca_total_pct=100 * razao(um['tempo_total_s'], x['tempo_total_s']),
                       fbc_sm_tempo=x['fbc_sm_tempo']) for x in weak]
        gravar(tabela, pasta_t / 'weak.csv')
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
        ks = [t['sms'] for t in tabela]
        axs[0].plot(ks, [t['t_kernel_s'] for t in tabela], 'o-', label='kernel')
        axs[0].plot(ks, [t['t_total_s'] for t in tabela], 's--', label='total')
        axs[0].set_ylim(bottom=0)
        axs[0].set_ylabel('Tempo (s)')
        axs[1].plot(ks, [t['eficiencia_fraca_pct'] for t in tabela], 'o-', label='kernel')
        axs[1].plot(ks, [t['eficiencia_fraca_total_pct'] for t in tabela], 's--', label='total')
        axs[1].axhline(100, ls='--', color='black', label='ideal')
        axs[1].set_ylabel('Eficiência fraca = T(1) / T(K) (%)')
        for ax in axs:
            ax.set_xlabel('SMs-alvo (K), lado da imagem = base·√K')
            ax.set_xticks(ks)
            ax.set_xticklabels([f"{t['sms']}\n{t['width']}²" for t in tabela])
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        fig.suptitle('Aproximação de escala fraca: pixels por SM-alvo constantes (dinâmico, padrão)')
        n += salvar(fig, pasta_g, 'weak_scaling.png')
    return n


def transferencia(resumo, pasta_t, pasta_g):
    d = filtrar(resumo, experimento='transferencia')
    if not d:
        return 0
    d = sorted(d, key=lambda x: (x['width'], x['memoria_host'], x['faixas'], -x['sobreposicao']))
    tabela = [dict(width=x['width'], memoria_host=x['memoria_host'], faixas=x['faixas'],
                   sobreposicao=x['sobreposicao'], t_h2d_s=x['tempo_h2d_s'], t_kernel_s=x['tempo_kernel_s'],
                   t_d2h_s=x['tempo_d2h_s'], t_total_s=x['tempo_total_s'],
                   t_sobreposto_s=x['tempo_sobreposto_s'], banda_d2h_gbs=x['banda_d2h_gbs'],
                   transferencia_pct=x['transferencia_pct'], nao_kernel_pct=x['nao_kernel_pct'], n=x['n'])
              for x in d]
    gravar(tabela, pasta_t / 'transferencia.csv')
    larguras = sorted({x['width'] for x in d})
    fig, axs = plt.subplots(1, len(larguras), figsize=(6 * len(larguras), 4.6), squeeze=False)
    for ax, w in zip(axs[0], larguras):
        xs = [x for x in d if x['width'] == w]
        rot = [f"{x['memoria_host']}\n{x['faixas']} faixa(s)\n{'com' if x['sobreposicao'] else 'sem'} sobrep."
               for x in xs]
        kern = [x['tempo_kernel_s'] * 1e3 for x in xs]
        resto = [(x['tempo_total_s'] - x['tempo_kernel_s']) * 1e3 for x in xs]
        ax.bar(range(len(xs)), kern, color='#1f77b4', label='kernel')
        ax.bar(range(len(xs)), resto, bottom=kern, color='#ff7f0e', label='total − kernel (inclui lacunas e reset)')
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(rot, fontsize=7)
        ax.set_ylim(0, 1.3 * max(k + r for k, r in zip(kern, resto)))  # espaço para a legenda
        ax.set_ylabel('Tempo total (ms), mediana')
        ax.set_title(f'{w}², região padrão')
        ax.grid(axis='y', alpha=.25)
        ax.legend(fontsize=7, loc='upper right')
    fig.suptitle('Transferência D2H: memória do host e sobreposição com o cálculo')
    return salvar(fig, pasta_g, 'transferencia.png')


def fma(resumo, pasta_t):
    d = filtrar(resumo, versao='cuda-sem-fma')
    legado = not d
    if legado:
        d = filtrar(resumo, versao='cuda-fma')
    if not d:
        return False
    tabela = []
    for x in sorted(d, key=lambda x: x['caso']):
        normal = [y for y in filtrar(resumo, versao='cuda', caso=x['caso'], width=x['width'],
                                     kernel=x['kernel'], bloco=x['bloco'], faixas=x['faixas'],
                                     sms_alvo=x['sms_alvo'], memoria_host=x['memoria_host'],
                                     sobreposicao=x['sobreposicao'])
                  if y['experimento'] in (('blocos', 'mitigacao') if legado else ('fma',))]
        tk = normal[0]['tempo_kernel_s'] if normal else NAN
        t_fma, t_sem = (x['tempo_kernel_s'], tk) if legado else (tk, x['tempo_kernel_s'])
        tabela.append(dict(caso=x['caso'], width=x['width'], kernel=x['kernel'], bloco=x['bloco'],
                           variante=x['versao'], identico_ao_sequencial=x['hash_ok'],
                           pixels_divergentes=x['pixels_divergentes'],
                           percentual_divergente=x['percentual_divergente'],
                           diferenca_maxima=x['diferenca_maxima'],
                           dentro_criterio_5_5=(ok(x['percentual_divergente']) and x['percentual_divergente'] <= 0.01
                                                and x['diferenca_maxima'] <= 1),
                           t_kernel_fma_s=t_fma, t_kernel_sem_fma_s=t_sem,
                           ganho_fma=razao(t_sem, t_fma)))
    return gravar(tabela, pasta_t / 'fma.csv')


def paradigmas(resumo, bases, res, caminho_omp, caminho_mpi, pasta_t, pasta_g):
    """Comparação contextual: cada paradigma contra o sequencial da própria coleta."""
    linhas = []
    for caso in CASOS:
        cands = [x for x in filtrar(resumo, versao='cuda', caso=caso, width=res)
                 if x['experimento'] in ('blocos', 'mitigacao') and ok(x['speedup_total'])]
        if not cands:
            continue
        pix = [x for x in cands if x['kernel'] == 'pixel']
        melhor_pix = min(pix, key=lambda x: x['tempo_total_s']) if pix else None
        melhor = min(cands, key=lambda x: x['tempo_total_s'])
        for rot, x in (('CUDA pixel (melhor bloco)', melhor_pix), ('CUDA melhor configuração', melhor)):
            if x is not None:
                linhas.append(dict(caso=caso, paradigma='CUDA', configuracao=f"{rot}: {x['kernel']} {x['bloco']}",
                                   p=x['sms_alvo'], unidade='SMs', tempo_s=x['tempo_total_s'],
                                   tempo_kernel_s=x['tempo_kernel_s'], t_seq_s=x['t_seq_s'],
                                   speedup=x['speedup_total'], eficiencia_pct=x['eficiencia_pct']))
        if caminho_omp and caminho_omp.is_file():
            with caminho_omp.open(encoding='utf-8', newline='') as f:
                omp = [r for r in csv.DictReader(f) if r.get('caso') == caso and inteiro(r.get('width')) == res]
            if omp:
                r = max(omp, key=lambda r: real(r['speedup']))
                linhas.append(dict(caso=caso, paradigma='OpenMP (Etapa 1)', configuracao=r['pol'],
                                   p=inteiro(r['threads']), unidade='threads', tempo_s=real(r['t_med']),
                                   tempo_kernel_s=NAN, t_seq_s=real(r['t_seq']), speedup=real(r['speedup']),
                                   eficiencia_pct=real(r['eficiencia'])))
        if caminho_mpi and caminho_mpi.is_file():
            with caminho_mpi.open(encoding='utf-8', newline='') as f:
                mpi = [r for r in csv.DictReader(f) if r.get('caso') == caso and r.get('escala') == 'forte'
                       and inteiro(r.get('width')) == res]
            if mpi:
                r = max(mpi, key=lambda r: real(r['speedup']))
                linhas.append(dict(caso=caso, paradigma='MPI (Etapa 2)', configuracao=r['politica'],
                                   p=inteiro(r['processos']), unidade='processos', tempo_s=real(r['t_med_s']),
                                   tempo_kernel_s=NAN, t_seq_s=real(r['t_seq_s']), speedup=real(r['speedup']),
                                   eficiencia_pct=real(r['eficiencia_pct'])))
    if not linhas:
        return 0
    gravar(linhas, pasta_t / 'paradigmas.csv')
    n = 0
    for caso in CASOS:
        xs = [l for l in linhas if l['caso'] == caso]
        if not xs:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.6))
        cores = {'OpenMP (Etapa 1)': '#9467bd', 'MPI (Etapa 2)': '#ff7f0e', 'CUDA': '#2ca02c'}
        ax.bar(range(len(xs)), [l['speedup'] for l in xs], color=[cores[l['paradigma']] for l in xs])
        for i, l in enumerate(xs):
            ax.text(i, l['speedup'], f"{l['speedup']:.1f}×\n{l['p']} {l['unidade']}", ha='center',
                    va='bottom', fontsize=8)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([f"{l['paradigma']}\n{l['configuracao']}" for l in xs], fontsize=7)
        ax.set_yscale('log')
        ax.set_ylabel('Speedup sobre o sequencial da própria coleta (log)')
        ax.set_title(f'Melhor speedup por paradigma — {CASOS[caso]}, {res}² (comparação contextual)')
        ax.grid(axis='y', alpha=.25)
        n += salvar(fig, pasta_g, f'paradigmas_{caso}.png')
    return n


# ---------------------------------------------------------------- principal

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--csv', type=Path, default=CSV_OFICIAL, help='CSV produzido pelo benchmark.py')
    p.add_argument('--graficos', type=Path, help='Pasta dos PNG (padrão: <nome-do-CSV>.dados/graficos/)')
    p.add_argument('--tabelas', type=Path, help='Pasta das tabelas (padrão: <nome-do-CSV>.dados/tabelas/)')
    p.add_argument('--openmp', type=Path, default=PASTA_REFS / 'openmp_etapa1_resumo.csv',
                   help='resumo_completo.csv da Etapa 1 (OpenMP)')
    p.add_argument('--mpi', type=Path, default=PASTA_REFS / 'mpi_etapa2_resumo.csv',
                   help='resumo_completo.csv da Etapa 2 (MPI)')
    p.add_argument('--somente-tabelas', action='store_true')
    p.add_argument('--permitir-invalidos', action='store_true', help='Diagnóstico: aceita coleta incompleta e exclui execuções inválidas')
    a = p.parse_args()
    arquivo = a.csv.resolve()
    smoke = arquivo.is_relative_to((RAIZ / 'output' / 'smoke').resolve())
    dados = arquivo.with_suffix('.dados')
    graficos = (a.graficos or dados / 'graficos').resolve()
    tabelas = (a.tabelas or dados / 'tabelas').resolve()
    for pasta in ([tabelas] if a.somente_tabelas else [tabelas, graficos]):
        if pasta.exists() and any(pasta.iterdir()):
            raise FileExistsError(f'Já há arquivos em {pasta}. Escolha outra pasta de saída.')
    linhas = ler_dados(arquivo, a.permitir_invalidos)
    bases = baselines(linhas)
    resumo = resumir(linhas, bases)
    res = res_base(linhas)
    gravar(bases, tabelas / 'baseline.csv')
    gravar(sorted(resumo, key=lambda d: tuple(str(d[c]) for c in CHAVES)), tabelas / 'resumo_completo.csv')
    gravar([dict(experimento=d['experimento'], caso=d['caso'], width=d['width'], kernel=d['kernel'],
                 bloco=d['bloco'], n=d['n'], cv_total_pct=d['cv_total_pct'], t_total_min_s=d['t_total_min_s'],
                 t_total_s=d['tempo_total_s'], t_total_max_s=d['t_total_max_s']) for d in resumo],
           tabelas / 'qualidade.csv')
    total = 0
    pasta_g = None if a.somente_tabelas else graficos
    melhores = {}
    for caso in CASOS:
        g, melhor = blocos(resumo, caso, res, tabelas, pasta_g)
        total += g
        melhores[caso] = melhor
        total += tempos(resumo, caso, res, melhor, tabelas, pasta_g)
        total += mitigacao(resumo, caso, res, tabelas, pasta_g)
        total += forte(resumo, caso, res, tabelas, pasta_g)
    total += fraca(resumo, tabelas, pasta_g)
    total += transferencia(resumo, tabelas, pasta_g)
    fma(resumo, tabelas)
    total += paradigmas(resumo, bases, res, a.openmp.resolve(), a.mpi.resolve(), tabelas, pasta_g)
    print(f'{len(linhas)} execuções válidas; {len(resumo)} configurações CUDA; resolução base {res}².')
    print(f'Tabelas: {tabelas}')
    if not a.somente_tabelas:
        print(f'{total} gráficos: {graficos}')
    for caso, m in melhores.items():
        if m:
            print(f"  Melhor bloco ({caso}): {m['bloco']} — kernel {m['tempo_kernel_s'] * 1e3:.3f} ms, "
                  f"speedup total {m['speedup_total']:.2f}x")
    for b in bases:
        if ok(b['deriva_pct']):
            print(f"  Deriva do sequencial ({b['caso']} {b['width']}²): {b['deriva_pct']:+.2f}%")
    if smoke:
        print('ATENÇÃO: dados de smoke test; não utilizar no relatório como medições oficiais.')
    print('Comparação com OpenMP/MPI é contextual: cada speedup usa o sequencial da própria coleta.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f'ERRO: {e}', file=sys.stderr)
        sys.exit(1)
