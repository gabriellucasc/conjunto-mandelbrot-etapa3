#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DEC107 - Etapa 3: benchmark da referência serial da Etapa 3 e dos kernels CUDA.

Execute na raiz do projeto:
  python codigos_auxiliares/benchmark.py --compilar-apenas
  python codigos_auxiliares/benchmark.py --preset smoke
  python codigos_auxiliares/benchmark.py --preset oficial --dry-run
  python codigos_auxiliares/benchmark.py --preset oficial
  python codigos_auxiliares/benchmark.py --preset forte --csv resultados/forte.csv --resume
  python codigos_auxiliares/benchmark.py --limpar-smoke

Experimentos (um por item do modelo do relatório; 'oficial' roda todos):
  blocos         kernel pixel, 4096², padrão e zoom: varredura de dimensões de bloco
  mitigacao      pixel x dinamico x realocacao (+ varredura de --rodada), com --perfil (FBC)
  forte          4096², kernel dinamico usando K SMs (--sms K), K = 1, 2, 4, ..., todos
  fraca          padrão: (a) GPU inteira em 4096², 8192², 16384²;
                 (b) K SMs proporcional aos pixels (K = 1, 4, 16; lado = 4096·√K)
  transferencia  host pinned x paginável, com e sem sobreposição (mesmas faixas)
  fma            variante compilada com -DMB_SEM_FMA (efeito na corretude)

Cada linha do CSV é um processo. O CUDA mede internamente (cudaEvent, aquecimento,
N repetições, mediana); 'rodadas' repete os processos em ordem embaralhada.
O sequencial da Etapa 3, adaptado da Etapa 1, fornece tempo e SHA-256.

No Windows, o nvcc precisa do cl.exe: o script chama o vcvars64.bat do MSVC no
mesmo cmd.exe. Use uma versão de MSVC suportada pelo Toolkit.
Sem nvcc, use --cuda-exe (já compilado).
Em GPU que também liga o monitor (TDR do Windows), os experimentos longos usam
--faixas (veja --faixas-forte e --faixas-fraca).
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime

RAIZ = Path(__file__).resolve().parent.parent
SRC = RAIZ / 'src'
OUT = RAIZ / 'output'
EXES = OUT / 'exe'
TRAB = OUT / 'trabalho'
RESULT = RAIZ / 'resultados'
CSV_OFICIAL = RESULT / 'resultados_consolidados.csv'
CSV_SMOKE = OUT / 'smoke' / 'smoke_resultados.csv'
SEQ_FONTE = SRC / 'mandelbrot_sequencial.c'
CUDA_FONTE = SRC / 'mandelbrot_cuda.cu'
EXT = '.exe' if os.name == 'nt' else ''

EXPERIMENTOS = ['blocos', 'mitigacao', 'forte', 'fraca', 'transferencia', 'fma']
BLOCOS_OFICIAIS = ['8x8', '16x8', '16x16', '32x4', '32x8', '8x32', '32x16', '32x32', '64x4', '128x2', '256x1']
BLOCOS_SMOKE = ['8x8', '16x16', '32x8']
RODADAS_REALOCACAO = [8, 16, 32, 64, 128]

COL_SEQ = ['versao','threads','schedule','chunk','width','height','max_iter',
           'real_a','real_b','imag_a','imag_b','tempo_calculo_s','tempo_escrita_s',
           'carga_min','carga_media','carga_max','fator_balanceamento',
           'trabalho_min','trabalho_media','trabalho_max']
COL_CUDA = ['versao','kernel','aritmetica','caso','width','height','max_iter',
            'real_a','real_b','imag_a','imag_b','bloco_x','bloco_y','threads_bloco',
            'grade_x','grade_y','blocos_total','memoria_host','repeticoes','aquecimento',
            'rodada_iter','faixas','sobreposicao','sms_alvo',
            'tempo_h2d_s','tempo_kernel_s','tempo_d2h_s','tempo_total_s','tempo_total_host_s',
            'tempo_kernel_min_s','tempo_total_min_s','tempo_setup_s','tempo_escrita_s',
            'tempo_sobreposto_s','trabalho_total','iteracoes_por_s','deterministico',
            'registradores_thread','memoria_local_bytes','blocos_ativos_sm','ocupacao_teorica',
            'passos_warp','eficiencia_simt',
            'perfil_tempo_kernel_s','sms_usados','fbc_sm_tempo','fbc_sm_trabalho','fbc_bloco_tempo',
            'gpu','compute_capability','sms',
            'referencia_arquivo','pixels_divergentes','percentual_divergente',
            'diferenca_maxima','dentro_limites']
# Campos copiados do _metricas.csv do CUDA para o consolidado, com o mesmo nome.
COPIADOS = ['tempo_h2d_s','tempo_kernel_s','tempo_d2h_s','tempo_total_s','tempo_sobreposto_s',
            'tempo_kernel_min_s','tempo_total_min_s','tempo_escrita_s','tempo_setup_s','tempo_total_host_s',
            'trabalho_total','iteracoes_por_s','eficiencia_simt','passos_warp',
            'registradores_thread','memoria_local_bytes','blocos_ativos_sm','ocupacao_teorica',
            'grade_x','grade_y','perfil_tempo_kernel_s','sms_usados','fbc_sm_tempo',
            'fbc_sm_trabalho','fbc_bloco_tempo','gpu','compute_capability','sms',
            'pixels_divergentes','percentual_divergente','diferenca_maxima']
COLS = ['run_id','estado','motivo','data_hora','experimento','fase','rodada','caso','width','height','max_iter',
        'versao','kernel','bloco','rodada_iter','faixas','sobreposicao','sms_alvo',
        'memoria_host','repeticoes', *COPIADOS,
        'hash','hash_ok','config_ok','tempo_wall_s','exe','perfil_csv']


class ConfigInviavel(RuntimeError):
    """Configuração que esta GPU não comporta (bloco grande demais, falta de memória)."""


# Mensagens do mandelbrot_cuda para configurações impossíveis nesta GPU.
INVIAVEL = ('excede os recursos', 'excede o limite', 'cabe em um SM', 'nao cabe', 'Imagem grande demais')


def exigir(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def cmd(c, cwd=None, timeout=1800, env=None, aceitar=(0,)):
    started = time.perf_counter()
    try:
        r = subprocess.run([str(v) for v in c], cwd=cwd, env=env, timeout=timeout,
                           capture_output=True, text=True, encoding='utf-8', errors='replace')
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(f'Timeout ({timeout}s): {c}') from e
    exigir(r.returncode in aceitar,
           f'Comando falhou ({r.returncode}): {" ".join(map(str,c))}\n{r.stdout[-1200:]}\n{r.stderr[-1600:]}')
    return r, time.perf_counter()-started


def linha_csv(path, colunas):
    exigir(path.is_file(), f'Arquivo ausente: {path}')
    with path.open(encoding='utf-8', newline='') as f:
        leitor = csv.DictReader(f)
        exigir(leitor.fieldnames == colunas,
               f'Cabeçalho incompatível em {path.name}: {leitor.fieldnames}')
        registros = list(leitor)
    exigir(len(registros) == 1, f'{path.name}: esperava somente uma linha; vieram {len(registros)}')
    return registros[0]


# ---------------------------------------------------------------- compilação

def seq_flags(args, caso, res):
    if args.cc == 'msvc':
        flags = ['/nologo', '/O2', '/openmp', '/fp:strict', '/std:c11',
                 f'/DWIDTH={res}', f'/DHEIGHT={res}']
        if caso == 'zoom':
            flags.append('/DCASO_ZOOM')
        return flags
    flags = ['-O2','-fopenmp','-ffp-contract=off']
    # Preserve os flags de cálculo da Etapa 1 em x86 32-bit.
    if args.sse2:
        flags += ['-msse2','-mfpmath=sse']
    flags += [f'-DWIDTH={res}', f'-DHEIGHT={res}']
    if caso == 'zoom':
        flags.append('-DCASO_ZOOM')
    # O MinGW da Etapa 1 gera 32 bits: uma matriz de 1 GiB (16384²) contígua pode
    # não caber nos 2 GB de endereços. Só o linker muda (4 GB no Windows 64 bits);
    # o código gerado e as contagens são os mesmos. Até 14189² (Etapa 2) não é usado.
    if os.name == 'nt' and res * res * 4 >= (1 << 30):
        flags.append('-Wl,--large-address-aware')
    return flags


def sequencial_exe(args, caso, res):
    flags = seq_flags(args, caso, res)
    exe = EXES / f'sequencial_{caso}_{res}{EXT}'
    compilador = 'cl' if args.cc == 'msvc' else args.gcc
    chave = hashlib.sha256(SEQ_FONTE.read_bytes() + repr([compilador, flags]).encode()).hexdigest()
    marca = Path(str(exe)+'.build')
    if exe.is_file() and marca.is_file() and marca.read_text() == chave:
        return exe
    print(f'Compilando sequencial: {exe.name}', flush=True)
    if args.cc == 'msvc':
        comando = [compilador, *flags, relativo_projeto(SEQ_FONTE),
                   '/Fe' + relativo_projeto(exe), '/Fo' + relativo_projeto(exe.with_suffix('.obj'))]
        compilar_msvc(args, comando)
    else:
        cmd([compilador, *flags, str(SEQ_FONTE), '-lm', '-o', str(exe)])
    marca.write_text(chave,encoding='ascii')
    return exe


def localizar_nvcc(args):
    item = shutil.which(args.nvcc)
    if not item and os.environ.get('CUDA_PATH'):
        candidato = Path(os.environ['CUDA_PATH']) / 'bin' / f'nvcc{EXT}'
        item = str(candidato) if candidato.is_file() else None
    exigir(item, f'nvcc não encontrado ({args.nvcc}). Instale o CUDA Toolkit, informe --nvcc '
                 'ou use --cuda-exe com um executável já compilado.')
    return str(Path(item).resolve())


def localizar_vcvars(args):
    if args.vcvars64:
        bat = Path(args.vcvars64).expanduser()
        exigir(bat.is_file(), f'Arquivo vcvars64.bat não encontrado: {bat}')
        return bat
    raizes = [Path(r'C:\Program Files (x86)\Microsoft Visual Studio'),
              Path(r'C:\Program Files\Microsoft Visual Studio')]
    for raiz in raizes:
        for versao in ('18', '2022', '2019'):
            for edicao in ('BuildTools', 'Community', 'Professional', 'Enterprise'):
                bat = raiz / versao / edicao / 'VC' / 'Auxiliary' / 'Build' / 'vcvars64.bat'
                if bat.is_file():
                    return bat
    return None


def relativo_projeto(valor):
    caminho = Path(valor)
    try:
        return str(caminho.relative_to(RAIZ))
    except ValueError:
        return str(caminho)


def compilar_msvc(args, comando):
    """No Windows o nvcc usa o cl.exe como compilador do host.

    Se o cl não estiver no PATH, chama vcvars64 e o nvcc no MESMO cmd.exe. O
    caminho do projeto pode ter acentos ("Ciência"): o .cmd recebe só caminhos
    relativos à raiz (ASCII), e o cmd.exe parte da raiz, definida pelo Python.
    """
    if os.name != 'nt' or shutil.which('cl'):
        cmd(comando, cwd=RAIZ, timeout=args.timeout)
        return
    bat = localizar_vcvars(args)
    exigir(bat, 'cl.exe (MSVC) não encontrado. Instale o Build Tools com C++ ou informe --vcvars64.')
    linha = subprocess.list2cmdline([relativo_projeto(c) for c in comando])
    texto = (f'@echo off\ncall "{bat}" >nul\nif errorlevel 1 exit /b 1\n'
             f'{linha}\nexit /b %errorlevel%\n')
    try:
        texto.encode('ascii')
    except UnicodeEncodeError as e:
        raise RuntimeError('Caminho do nvcc ou do vcvars64 com caracteres não ASCII; '
                           'coloque o cl no PATH (Developer Command Prompt).') from e
    with tempfile.TemporaryDirectory(prefix='mandelbrot_nvcc_') as pasta_tmp:
        script = Path(pasta_tmp) / 'compilar_cuda.cmd'
        script.write_text(texto, encoding='ascii')
        cmd(['cmd.exe', '/d', '/c', str(script)], cwd=RAIZ, timeout=args.timeout)


def cuda_exe(args, sem_fma=False):
    pronto = args.cuda_sem_fma_exe if sem_fma else args.cuda_exe
    if pronto:
        exe = Path(pronto).expanduser().resolve()
        exigir(exe.is_file(), f'Executável CUDA não encontrado: {exe}')
        return exe
    exe = EXES / f'mandelbrot_cuda{"_sem_fma" if sem_fma else ""}{EXT}'
    nvcc = localizar_nvcc(args)
    exigir(not any(a in ('--use_fast_math', '-use_fast_math') or 'fmad' in a
                   or 'MB_SEM_FMA' in a for a in args.nvcc_arg),
           'A bateria controla --fmad, MB_SEM_FMA e mantém a aritmética FP64 de referência.')
    flags = ['-O3', f'-arch={args.arch}', '--fmad=false',
             *(['-DMB_SEM_FMA'] if sem_fma else []), *args.nvcc_arg]
    chave = hashlib.sha256(CUDA_FONTE.read_bytes() + repr([nvcc, flags]).encode()).hexdigest()
    marca = Path(str(exe) + '.build')
    if not (exe.is_file() and marca.is_file() and marca.read_text() == chave):
        print(f'Compilando CUDA: {exe.name} ({" ".join(flags)})', flush=True)
        compilar_msvc(args, [nvcc, *flags, '-o', relativo_projeto(exe), relativo_projeto(CUDA_FONTE)])
        marca.write_text(chave, encoding='ascii')
    return exe


# ---------------------------------------------------------------- GPU

def sondar_gpu(exe, args):
    """Execução mínima para descobrir GPU, SMs e watchdog (TDR)."""
    TRAB.mkdir(parents=True, exist_ok=True)
    prefixo = TRAB / 'sonda_gpu'
    cmd([exe, '--width', 64, '--height', 64, '--repeticoes', 1, '--aquecimento', 0,
         '--saida', prefixo], cwd=TRAB, timeout=args.timeout)
    m = linha_csv(Path(str(prefixo) + '_metricas.csv'), COL_CUDA)
    amb = {}
    for linha in Path(str(prefixo) + '_ambiente.txt').read_text(encoding='utf-8', errors='replace').splitlines():
        if '=' in linha and not linha.startswith(' '):
            k, v = linha.split('=', 1)
            amb[k] = v
    return dict(gpu=m['gpu'], cc=m['compute_capability'], sms=int(m['sms']),
                tdr=amb.get('limite_tempo_kernel', '?'), driver=amb.get('driver_cuda', '?'),
                runtime=amb.get('runtime_cuda', '?'), nvcc=amb.get('nvcc', '?'),
                host_compiler=amb.get("compilador_host", "?"), fp64=amb.get('razao_fp32_fp64', '?'))


def testar_tdr(exe, args):
    """Roda uma vez os lançamentos mais longos da bateria oficial.

    Com o watchdog do Windows (TDR) ativo, um kernel de ~2 s é abortado. Se um
    destes falhar, aumente a opção indicada ANTES de iniciar a bateria oficial
    (mudar as faixas no meio da coleta cria configurações diferentes no CSV).
    """
    res = args.res or 4096
    dimensoes = ['--width', res, '--height', res]
    testes = [
        ('forte: 1 SM, zoom', [*dimensoes, '--caso', 'zoom', '--kernel', 'dinamico', '--sms', 1,
                               '--faixas', args.faixas_forte], '--faixas-forte'),
        ('forte: 1 SM, padrão', [*dimensoes, '--caso', 'padrao', '--kernel', 'dinamico', '--sms', 1,
                                 '--faixas', args.faixas_forte], '--faixas-forte'),
        (f'fraca: {4 * res}², GPU inteira', ['--width', 4 * res, '--height', 4 * res,
                                             '--faixas', args.faixas_fraca], '--faixas-fraca'),
        ('blocos: 8x8, padrão', [*dimensoes, '--caso', 'padrao', '--bloco', '8x8',
                                 '--faixas', args.faixas_base], '--faixas-base'),
        ('blocos: 32x32, zoom', [*dimensoes, '--caso', 'zoom', '--bloco', '32x32',
                                 '--faixas', args.faixas_base], '--faixas-base'),
        ('mitigação: realocação, rodada 8, zoom', [*dimensoes, '--caso', 'zoom', '--kernel', 'realocacao',
                                                   '--bloco', args.bloco_realocacao, '--rodada', 8,
                                                   '--faixas', args.faixas_base], '--faixas-base'),
    ]
    print('Teste dos lançamentos mais longos da bateria (watchdog do Windows):')
    falhas = 0
    for nome, extra, opcao in testes:
        limpar_trabalho()
        prefixo = TRAB / 'teste_tdr'
        try:
            cmd([exe, *extra, '--repeticoes', 1, '--aquecimento', 0, '--saida', prefixo],
                       cwd=TRAB, timeout=args.timeout)
            m = linha_csv(Path(str(prefixo) + '_metricas.csv'), COL_CUDA)
            por_faixa = float(m['tempo_kernel_s']) / int(m['faixas'])
            print(f'  OK    {nome}: kernel {float(m["tempo_kernel_s"]):.2f} s em {m["faixas"]} '
                  f'faixa(s), ~{por_faixa:.2f} s por lançamento em média')
        except RuntimeError as e:
            msg = str(e)
            if any(m in msg for m in INVIAVEL):
                print(f'  INVIÁVEL {nome}: {msg.strip().splitlines()[-1]}')
                continue
            falhas += 1
            if 'timed out' in msg or 'TDR' in msg:
                print(f'  FALHOU {nome}: watchdog. Aumente {opcao} e repita.')
            else:
                print(f'  FALHOU {nome}: {msg.strip().splitlines()[-1]}')
    limpar_trabalho()
    if falhas:
        print('Corrija as faixas antes da bateria oficial; os mesmos valores devem ser usados nela.')
    else:
        print('Nenhum lançamento abortado: pode iniciar a bateria oficial com estas faixas.')
    return falhas


def potencias_ate(n):
    ks = [1]
    while ks[-1] * 2 < n:
        ks.append(ks[-1] * 2)
    if ks[-1] != n:
        ks.append(n)
    return ks


# ---------------------------------------------------------------- plano

def planejar(args, sms_total):
    smoke = args.preset == 'smoke'
    res = args.res or (128 if smoke else 4096)
    rodadas = args.rodadas if args.rodadas is not None else (1 if smoke else 3)
    ini = args.baseline_ini if args.baseline_ini is not None else (1 if smoke else 3)
    fim = args.baseline_fim if args.baseline_fim is not None else (1 if smoke else 2)
    exigir(min(rodadas, ini, fim) > 0, 'Rodadas e baselines precisam ser positivos')
    exigir(res >= 2, 'Resolução mínima 2x2')
    exigir(sms_total >= 1, 'Número de SMs precisa ser positivo')
    exps = EXPERIMENTOS if args.preset in ('smoke', 'oficial') else [args.preset]
    casos = ['padrao', 'zoom']
    blocos = BLOCOS_SMOKE if smoke else BLOCOS_OFICIAIS
    rodadas_realoc = [8, 32] if smoke else RODADAS_REALOCACAO
    mi = {'padrao': 1000, 'zoom': 5000}
    cuda = []

    def novo(exp, caso, w, kernel='pixel', bloco=None, rodada_iter=0, faixas=None, sobre=1,
             sms=0, mem='pinned', perfil=False, versao='cuda'):
        if faixas is None:
            faixas = args.faixas_base
        if bloco is None:
            bloco = args.bloco_realocacao if kernel == 'realocacao' else args.bloco
        if kernel == 'realocacao' and not rodada_iter:
            rodada_iter = 32
        cuda.append(dict(experimento=exp, caso=caso, width=w, height=w, max_iter=mi[caso],
                         versao=versao, kernel=kernel, bloco=bloco, rodada_iter=rodada_iter,
                         faixas=faixas, sobreposicao=sobre, sms=sms, memoria_host=mem,
                         perfil=perfil))

    for exp in exps:
        if exp == 'blocos':
            for caso in casos:
                for b in blocos:
                    novo(exp, caso, res, 'pixel', b)
        elif exp == 'mitigacao':
            for caso in casos:
                for k in ('pixel', 'dinamico', 'realocacao'):
                    novo(exp, caso, res, k, perfil=True)
                for r in rodadas_realoc:
                    if r != 32:
                        novo(exp, caso, res, 'realocacao', rodada_iter=r)
        elif exp == 'forte':
            for caso in casos:
                for k in args.kernels_forte.split(','):
                    exigir(k in ('dinamico', 'realocacao'), f'Kernel persistente inválido: {k}')
                    for K in potencias_ate(sms_total):
                        novo(exp, caso, res, k, faixas=args.faixas_forte, sms=K, perfil=True)
        elif exp == 'fraca':
            for f in (1, 2, 4):   # (a) GPU inteira, problema crescente
                novo(exp, 'padrao', res * f, 'pixel', faixas=args.faixas_fraca)
            for K in (1, 4, 16):  # (b) pixels por SM constantes
                if K <= sms_total:
                    novo(exp, 'padrao', int(round(res * math.sqrt(K))), 'dinamico',
                         faixas=args.faixas_forte, sms=K)
        elif exp == 'transferencia':
            for mem in ('pinned', 'paginavel'):
                novo(exp, 'padrao', res, 'pixel', faixas=args.faixas_base, mem=mem)
                for w in (res, 4 * res):
                    for sobre in (1, 0):
                        novo(exp, 'padrao', w, 'pixel', faixas=args.faixas_fraca, sobre=sobre, mem=mem)
        elif exp == 'fma':
            for caso in casos:
                novo(exp, caso, res, 'pixel')
                novo(exp, caso, res, 'pixel', versao='cuda-sem-fma')

    # Referências sequenciais: baseline repetido na resolução base; uma
    # execução nas demais (necessária para o SHA-256 de cada tamanho).
    problemas = sorted({(j['caso'], j['width']) for j in cuda}, key=lambda t: (t[1], t[0]))
    plano = []
    for caso, w in problemas:
        base = dict(experimento='sequencial', caso=caso, width=w, height=w, max_iter=mi[caso],
                    versao='sequencial', kernel='', bloco='', rodada_iter=0, faixas=0,
                    sobreposicao=0, sms=0, memoria_host='', perfil=False)
        if w == res:
            plano += [{**base, 'fase': 'baseline_ini', 'rodada': r} for r in range(1, ini + 1)]
        else:
            plano.append({**base, 'fase': 'referencia', 'rodada': 1})
    rng = random.Random(args.seed)
    for exp in exps:
        doexp = [j for j in cuda if j['experimento'] == exp]
        n = rodadas
        for r in range(1, n + 1):
            rodada = [dict(j, fase='medicao', rodada=r) for j in doexp]
            rng.shuffle(rodada)
            plano += rodada
    for caso, w in problemas:
        if w == res:
            base = next(j for j in plano if j['versao'] == 'sequencial' and j['caso'] == caso
                        and j['width'] == w)
            plano += [{**base, 'fase': 'baseline_fim', 'rodada': r} for r in range(1, fim + 1)]
    for i, job in enumerate(plano, 1):
        job['run_id'] = (f"{job['experimento']}|{job['caso']}|{job['width']}|{job['versao']}|"
                         f"{job['kernel']}|b{job['bloco']}|r{job['rodada_iter']}|f{job['faixas']}|"
                         f"o{job['sobreposicao']}|k{job['sms']}|{job['memoria_host']}|"
                         f"{job['fase']}|n{job['rodada']}")
        job['id'] = f'e{i:06d}'
    exigir(len({j['run_id'] for j in plano}) == len(plano), 'run_id duplicado no plano')
    return plano, res


# ---------------------------------------------------------------- CSV

def carregar_existente(path, args):
    if not path.exists():
        return {}, {}
    exigir(args.resume, f'{path} já existe: use --resume ou --recomecar')
    with path.open(encoding='utf-8', newline='') as f:
        leitor = csv.DictReader(f)
        exigir(leitor.fieldnames == COLS, 'Formato de CSV anterior incompatível')
        rows = list(leitor)
    feitos = {r['run_id']: r for r in rows}
    exigir(len(feitos) == len(rows) and all(
        r['run_id'] and None not in r and None not in r.values()
        and r['estado'] in ('medido', 'inviavel') for r in rows),
        'CSV contém registro incompleto ou duplicado; preserve o arquivo antes de corrigi-lo.')
    refs = {}
    for r in rows:
        chave = (r['caso'], int(r['width']), int(r['height']), int(r['max_iter']))
        if r['versao'] == 'sequencial' and r['hash']:
            if chave in refs:
                exigir(refs[chave] == r['hash'], 'Referências sequenciais divergentes no CSV anterior')
            refs[chave] = r['hash']
    return feitos, refs


def anexar(path, row):
    novo = not path.exists() or not path.stat().st_size
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        if novo:
            w.writeheader()
        w.writerow({c: row.get(c, '') for c in COLS})


def limpar_trabalho():
    TRAB.mkdir(parents=True, exist_ok=True)
    for p in TRAB.iterdir():
        if p.is_file():
            # Só arquivos temporários sob output/trabalho; não mexer em resultados históricos.
            p.unlink()


def limpar_smoke():
    """Remove apenas artefatos descartáveis; preserva executáveis e referências."""
    for pasta in (OUT / 'smoke', TRAB):
        exigir(pasta.parent.resolve() == OUT.resolve(), f'Destino de limpeza fora de output/: {pasta}')
        exigir(pasta.name in ('smoke', 'trabalho'), f'Pasta não autorizada para limpeza: {pasta}')
        if pasta.is_symlink():
            raise RuntimeError(f'Limpeza recusada: pasta simbólica: {pasta}')
        if not pasta.exists():
            print(f'Já está vazia/ausente: {pasta.relative_to(RAIZ)}')
            continue
        exigir(pasta.is_dir(), f'Não é uma pasta: {pasta}')
        removidos = 0
        for item in pasta.iterdir():
            if item.is_symlink() or item.is_file():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)
            else:
                raise RuntimeError(f'Tipo de arquivo inesperado; limpeza interrompida: {item}')
            removidos += 1
        print(f'Limpeza: {pasta.relative_to(RAIZ)} ({removidos} itens removidos)')
    print('Preservados: src/, codigos_auxiliares/, output/exe/, output/ref/ e resultados/.')


def guardar_binario(origem, destino):
    pasta = REF
    if os.name == 'nt':
        # Preserva os nomes usados na validação, mesmo quando o .tmp excede MAX_PATH.
        caminho = str(pasta)
        if not caminho.startswith('\\\\?\\'):
            if caminho.startswith('\\\\'):
                caminho = '\\\\?\\UNC\\' + caminho[2:]
            else:
                caminho = '\\\\?\\' + caminho
        pasta = Path(caminho)
    final = pasta / destino
    if final.exists():
        return
    temporario = final.with_suffix(final.suffix + '.tmp')
    shutil.copy2(origem, temporario)
    temporario.replace(final)


# ---------------------------------------------------------------- execução

def executar(job, seq, exe, args, refs, sms_total, destino_perfil):
    limpar_trabalho()
    nome = job['id']
    identificador = hashlib.sha256(job['run_id'].encode('utf-8')).hexdigest()[:16]
    env = os.environ.copy()
    row = {k: job[k] for k in ('run_id', 'experimento', 'fase', 'rodada', 'caso', 'width', 'height',
                               'max_iter', 'versao', 'kernel', 'bloco', 'memoria_host')}
    row['estado'] = 'medido'
    row['data_hora'] = datetime.now().isoformat(timespec='seconds')
    if job['versao'] == 'sequencial':
        # O sequencial grava nomes fixos no diretório de trabalho.
        env.pop('OMP_SCHEDULE', None)
        env['OMP_NUM_THREADS'] = '1'
        _, wall = cmd([seq], cwd=TRAB, timeout=args.timeout, env=env)
        m = linha_csv(TRAB / 'metricas_sequencial.csv', COL_SEQ)
        arq = TRAB / 'mandelbrot_sequencial.bin'
        row.update(tempo_kernel_s=m['tempo_calculo_s'], tempo_total_s=m['tempo_calculo_s'],
                   tempo_escrita_s=m['tempo_escrita_s'], trabalho_total=m['trabalho_max'],
                   repeticoes=1, exe=seq.name)
        config = (m['versao'] == 'sequencial' and int(m['threads']) == 1 and
                  int(m['width']) == job['width'] and int(m['height']) == job['height'] and
                  int(m['max_iter']) == job['max_iter'])
    else:
        prefixo = TRAB / nome
        comando = [exe, '--caso', job['caso'], '--width', job['width'], '--height', job['height'],
                   '--max-iter', job['max_iter'], '--kernel', job['kernel'], '--bloco', job['bloco'],
                   '--repeticoes', args.reps, '--aquecimento', args.aquecimento,
                   '--faixas', job['faixas'], '--memoria-host', job['memoria_host'],
                   '--saida', prefixo]
        if job['rodada_iter']:
            comando += ['--rodada', job['rodada_iter']]
        if job['sms']:
            comando += ['--sms', job['sms']]
        if job['perfil']:
            comando.append('--perfil')
        if not job['sobreposicao']:
            comando.append('--sem-sobreposicao')
        sem_fma = job['versao'] == 'cuda-sem-fma'
        ref_bin = REF / f"sequencial_{job['caso']}_{job['width']}.bin"
        if sem_fma:
            exigir(ref_bin.is_file(), f'Referência serial ausente: {ref_bin}')
            comando += ['--referencia', ref_bin]  # código 3 = fora do critério: esperado no FMA
        try:
            _, wall = cmd(comando, cwd=TRAB, timeout=args.timeout, env=env,
                          aceitar=(0, 3) if sem_fma else (0,))
        except RuntimeError as e:
            if any(m in str(e) for m in INVIAVEL):
                raise ConfigInviavel(str(e).strip().splitlines()[-1]) from e
            raise
        m = linha_csv(Path(str(prefixo) + '_metricas.csv'), COL_CUDA)
        arq = Path(str(prefixo) + '.bin')
        row.update({c: m[c] for c in COPIADOS})
        row.update(rodada_iter=job['rodada_iter'] or '', faixas=m['faixas'],
                   sobreposicao=m['sobreposicao'], sms_alvo=m['sms_alvo'],
                   repeticoes=m['repeticoes'], exe=exe.name)
        bx, by = (int(v) for v in job['bloco'].split('x'))
        config = (m['kernel'] == job['kernel'] and m['caso'] == job['caso'] and
                  int(m['width']) == job['width'] and int(m['height']) == job['height'] and
                  int(m['max_iter']) == job['max_iter'] and
                  int(m['bloco_x']) == bx and int(m['bloco_y']) == by and
                  1 <= int(m['faixas']) <= job['faixas'] and
                  int(m['sobreposicao']) == job['sobreposicao'] and
                  int(m['sms_alvo']) == (job['sms'] or sms_total) and
                  m['memoria_host'] == job['memoria_host'] and
                  int(m['repeticoes']) == args.reps and
                  int(m['aquecimento']) == args.aquecimento and
                  m['deterministico'] == '1' and
                  m['aritmetica'] == ('professor-i-v2-sem-fma' if sem_fma else 'professor-i-v2-fma') and
                  (not job['rodada_iter'] or int(m['rodada_iter']) == job['rodada_iter']))
        if job['perfil']:
            # Perfil por SM sempre; por bloco só na 1a rodada (pode ter dezenas de milhares de linhas).
            # Usa o mesmo identificador dos brutos para manter os caminhos curtos.
            destino_perfil.mkdir(parents=True, exist_ok=True)
            perfil_sms = destino_perfil / f'{identificador}_sms.csv'
            shutil.copy2(Path(str(prefixo) + '_sms.csv'), perfil_sms)
            if job['rodada'] == 1:
                shutil.copy2(Path(str(prefixo) + '_blocos.csv'), destino_perfil / f'{identificador}_blocos.csv')
            row['perfil_csv'] = relativo_projeto(perfil_sms).replace('\\', '/')
            # Um exemplo do _ambiente.txt (GPU, kernel compilado e definições de
            # cada tempo e do FBC) fica junto dos resultados para o relatório.
            exemplo = destino_perfil.parent / 'ambiente_cuda.txt'
            if not exemplo.exists():
                shutil.copy2(Path(str(prefixo) + '_ambiente.txt'), exemplo)
    row['tempo_wall_s'] = f'{wall:.6f}'
    exigir(arq.is_file() and arq.stat().st_size == job['width'] * job['height'] * 4,
           f'Matriz binária ausente ou tamanho inválido: {arq}')
    row['hash'] = sha256(arq)
    chave = (job['caso'], job['width'], job['height'], job['max_iter'])
    if chave not in refs:
        exigir(job['versao'] == 'sequencial', 'Falta referência sequencial antes da execução CUDA')
        refs[chave] = row['hash']
    row['hash_ok'] = str(row['hash'] == refs[chave])
    if job['versao'] == 'sequencial':
        exigir(config and row['hash_ok'] == 'True', 'O sequencial mudou de configuração ou matriz.')
    bruto = destino_perfil.parent / 'brutos'
    bruto.mkdir(parents=True, exist_ok=True)
    if job['versao'] == 'sequencial':
        shutil.copy2(TRAB / 'metricas_sequencial.csv', bruto / f'{identificador}_metricas.csv')
    else:
        for sufixo in ('_metricas.csv', '_reps.csv', '_ambiente.txt'):
            shutil.copy2(Path(str(prefixo) + sufixo), bruto / f'{identificador}{sufixo}')
    row['config_ok'] = str(bool(config))
    if job['versao'] == 'sequencial':
        destino = f"sequencial_{job['caso']}_{job['width']}.bin"
        if job['fase'] in ('referencia', 'baseline_ini'):
            guardar_binario(arq, destino)
    elif (job['rodada'] == 1 and job['rodada_iter'] in (0, 32)
          and (job['experimento'] in ('mitigacao', 'fma'))):
        # Matrizes de cada kernel (e da variante FMA) para o validar_professor.py.
        destino = f"{job['versao']}_{job['kernel']}_{job['caso']}_{job['width']}.bin"
        if config and (sem_fma or row['hash_ok'] == 'True'):
            guardar_binario(arq, destino)
    return row


def versao_ferramenta(comando, primeira=False):
    try:
        r = subprocess.run(comando, capture_output=True, text=True, timeout=30,
                           encoding='utf-8', errors='replace')
        linhas = [l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip()]
        return (linhas[0] if primeira else linhas[-1]) if linhas else '?'
    except (OSError, subprocess.SubprocessError):
        return 'indisponível'


def memoria_host():
    if os.name == 'nt':
        kib = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kib)):
            return f'{kib.value / 2**20:.2f} GiB instalados'
    elif hasattr(os, 'sysconf'):
        return f'{os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30:.2f} GiB'
    return 'indisponível'


def registrar_ambiente(args, plan, csv_path, exe, gpu):
    destino = csv_path.with_name('ambiente.md') if csv_path == CSV_OFICIAL else csv_path.with_suffix('.ambiente.md')
    anterior = destino.read_text(encoding='utf-8') if destino.is_file() else ''
    separador = '## Condições e observações manuais'
    manual = anterior[anterior.index(separador):] if separador in anterior else (
        separador + '\n- Plano de energia, temperatura, monitor ligado na GPU, aplicações abertas: (preencher)\n')
    smi = versao_ferramenta(['nvidia-smi', '--query-gpu=name,driver_version,clocks.max.sm,'
                             'clocks.max.mem,power.limit,pcie.link.gen.max,pcie.link.width.max',
                             '--format=csv,noheader'])
    dados = ['# Ambiente do benchmark CUDA', '',
             f'- Registro: {datetime.now().isoformat(timespec="seconds")}',
             f'- Sistema: {platform.platform()}', f'- CPU: {platform.processor()}',
             f'- Processadores lógicos: {os.cpu_count()}; RAM do host: {memoria_host()}',
             f'- GPU: {gpu["gpu"]} (compute capability {gpu["cc"]}, {gpu["sms"]} SMs, '
             f'razão FP32/FP64 {gpu["fp64"]})',
             f'- Watchdog do SO (TDR) ativo na GPU: {gpu["tdr"]}',
             f'- Driver CUDA: {gpu["driver"]}; runtime: {gpu["runtime"]}; nvcc do binário: {gpu["nvcc"]}',
             f'- nvidia-smi: {smi}',
             f'- Compilador do serial: {args.cc}' + (
                 f' ({versao_ferramenta([args.gcc, "--version"], primeira=True)})' if args.cc == 'gcc' else
                 f' (host do CUDA: {gpu["host_compiler"]})'),
             f'- Flags do serial para o padrão 4096²: {" ".join(seq_flags(args, "padrao", 4096))}',
             f'- Flags CUDA: `-O3 -arch={args.arch} --fmad=false' + ''.join(' ' + a for a in args.nvcc_arg) + '`'
             + (' (executável fornecido por --cuda-exe)' if args.cuda_exe else ''),
             f'- Executável CUDA: `{exe}`',
             f'- Fonte sequencial SHA-256: `{sha256(SEQ_FONTE)}`',
             f'- Fonte CUDA SHA-256: `{sha256(CUDA_FONTE)}`',
             f'- Repetições internas por processo: {args.reps} (+{args.aquecimento} aquecimento)',
             f'- Execuções planejadas: {len(plan)}',
             f'- Chamada: `{" ".join(sys.argv)}`', '', manual.rstrip(), '']
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text('\n'.join(dados), encoding='utf-8')


def args_cli():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--preset', choices=['smoke', 'oficial', *EXPERIMENTOS], default='smoke')
    p.add_argument('--res', type=int, help='Lado da imagem base (personaliza o preset)')
    p.add_argument('--rodadas', type=int, help='Processos repetidos por configuração (padrão 3)')
    p.add_argument('--reps', type=int, help='Repetições medidas dentro de cada processo (padrão 5)')
    p.add_argument('--aquecimento', type=int, default=1, help='Execuções descartadas por processo')
    p.add_argument('--baseline-ini', type=int)
    p.add_argument('--baseline-fim', type=int)
    p.add_argument('--bloco', default='16x16', help='Bloco dos kernels pixel/dinamico fora da varredura')
    p.add_argument('--bloco-realocacao', default='256x1', help='Bloco do kernel realocacao (múltiplo de 32)')
    p.add_argument('--kernels-forte', default='dinamico', help='Persistentes na escalabilidade forte')
    p.add_argument('--faixas-base', type=int, default=1,
                   help='Faixas em blocos/mitigacao/fma (aumente só se o Windows abortar o kernel)')
    p.add_argument('--faixas-forte', type=int, default=32,
                   help='Faixas com poucos SMs (evita TDR: cada lançamento fica curto)')
    p.add_argument('--faixas-fraca', type=int, default=32, help='Faixas nas imagens grandes')
    p.add_argument('--sms-total', type=int, help='Só para --dry-run: número de SMs presumido')
    p.add_argument('--seed', type=int, default=2026)
    p.add_argument('--timeout', type=float, default=1800)
    p.add_argument('--cc', choices=['msvc', 'gcc'], default='msvc' if os.name == 'nt' else 'gcc',
                   help='Compilador do sequencial (Windows: MSVC x64; Linux: GCC)')
    p.add_argument('--gcc', default='gcc', help='Executável GCC quando --cc gcc')
    p.add_argument('--nvcc', default='nvcc')
    p.add_argument('--arch', default='native', help='Arquitetura do nvcc (RTX 5060: sm_120)')
    p.add_argument('--nvcc-arg', action='append', default=[], help='Argumento extra para o nvcc')
    p.add_argument('--vcvars64', help='Caminho do vcvars64.bat do MSVC x64 (Windows)')
    p.add_argument('--cuda-exe', help='Executável CUDA já compilado (dispensa o nvcc)')
    p.add_argument('--cuda-sem-fma-exe', help='Executável CUDA compilado com -DMB_SEM_FMA')
    p.add_argument('--sse2', action=argparse.BooleanOptionalAction, default=True,
                   help='Mantém -msse2 -mfpmath=sse da Etapa 1 (use --no-sse2 em plataformas não x86)')
    p.add_argument('--csv', type=Path, help='Local do consolidado CSV')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--limpar-smoke', action='store_true',
                   help='Apaga somente output/smoke/ e output/trabalho/, sem compilar nem executar')
    p.add_argument('--compilar-apenas', action='store_true',
                   help='Compila o serial e as variantes CUDA do preset, sem executar programas')
    p.add_argument('--testar-tdr', action='store_true',
                   help='Executa lançamentos longos para verificar o watchdog (fora da bateria)')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--recomecar', action='store_true')
    a = p.parse_args()
    smoke = a.preset == 'smoke'
    a.reps = a.reps if a.reps is not None else (2 if smoke else 5)
    exigir(a.reps > 0 and a.aquecimento >= 0, 'Repetições positivas e aquecimento >= 0')
    exigir(all(1 <= f <= 256 for f in (a.faixas_base, a.faixas_forte, a.faixas_fraca)),
           'Faixas entre 1 e 256')
    return a


def main():
    args = args_cli()
    if args.limpar_smoke:
        exigir(not any((args.dry_run, args.compilar_apenas, args.resume, args.recomecar, args.csv is not None)),
               '--limpar-smoke não pode ser combinado com outras ações')
        limpar_smoke()
        return 0
    global TRAB, REF
    exigir(not (args.resume and args.recomecar), '--resume e --recomecar são exclusivos')
    exigir(not (args.compilar_apenas and args.testar_tdr), 'Escolha compilação ou teste de TDR.')
    exigir(args.timeout > 0, 'Timeout deve ser positivo.')
    exigir(args.cc != 'msvc' or os.name == 'nt', 'MSVC requer Windows.')
    exigir(1 <= args.reps <= 1000 and 0 <= args.aquecimento <= 1000,
           'Repetições: 1–1000. Aquecimento: 0–1000.')
    csv_path = args.csv.resolve() if args.csv else (CSV_SMOKE if args.preset == 'smoke' else CSV_OFICIAL)
    if args.recomecar:
        original = csv_path
        csv_path = csv_path.with_name(f'{csv_path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.csv')
        print(f'Coleta anterior preservada em {original}; nova coleta em {csv_path}.')
    dados = csv_path.with_suffix('.dados')
    destino_perfil = dados / 'perfil'
    manifesto = dados / 'plano.json'
    concluido = dados / 'concluido'
    if not args.compilar_apenas and not args.testar_tdr and not args.dry_run:
        REF = dados / 'ref'
        exigir(args.resume or (not csv_path.exists() and not dados.exists()),
               f'Coleta já existente em {csv_path}. Use --resume ou escolha outro --csv.')
    if args.dry_run:
        sms_total = args.sms_total or 8
        plano, res = planejar(args, sms_total)
        print(f'Plano {args.preset}: {len(plano)} execuções; CSV: {csv_path}')
        if not args.sms_total:
            print('  (dry-run: SMs presumidos = 8; a execução real consulta a GPU; use --sms-total)')
        for exp in ['sequencial', *EXPERIMENTOS]:
            js = [j for j in plano if j['experimento'] == exp]
            if js:
                tamanhos = sorted({j['width'] for j in js})
                print(f'  {exp:13s} {len(js):4d} execuções; lados {tamanhos}')
        print('Dry-run: nenhum arquivo compilado, executado ou alterado.')
        return 0
    EXES.mkdir(parents=True, exist_ok=True)
    if args.compilar_apenas:
        plano, _ = planejar(args, args.sms_total or 32)
        for caso, res in sorted({(j['caso'], j['width']) for j in plano if j['versao'] == 'sequencial'}):
            print(f'Serial pronto: {sequencial_exe(args, caso, res)}')
        print(f'CUDA pronto: {cuda_exe(args)}')
        if any(j['versao'] == 'cuda-sem-fma' for j in plano) and (not args.cuda_exe or args.cuda_sem_fma_exe):
            print(f'CUDA sem FMA pronto: {cuda_exe(args, sem_fma=True)}')
        return 0

    with tempfile.TemporaryDirectory(prefix='trabalho_', dir=EXES.parent) as pasta:
        TRAB = Path(pasta)
        exe = cuda_exe(args)
        gpu = sondar_gpu(exe, args)
        print(f'GPU: {gpu["gpu"]} | CC {gpu["cc"]} | {gpu["sms"]} SMs | TDR ativo: {gpu["tdr"]}')
        if args.testar_tdr:
            return int(bool(testar_tdr(exe, args)))
        return coletar(args, csv_path, destino_perfil, manifesto, concluido, exe, gpu)


def coletar(args, csv_path, destino_perfil, manifesto, concluido, exe, gpu):
    plano, res = planejar(args, gpu['sms'])
    print(f'Plano {args.preset}: {len(plano)} execuções; CSV: {csv_path}')
    feitos, refs = carregar_existente(csv_path, args)
    exe_sem_fma = cuda_exe(args, sem_fma=True) if any(j['versao'] == 'cuda-sem-fma' for j in plano) else None
    seqs = {(caso, lado): sequencial_exe(args, caso, lado)
            for caso, lado in sorted({(j['caso'], j['width']) for j in plano
                                      if j['versao'] == 'sequencial'})}
    identificacao = dict(jobs=[j['run_id'] for j in plano], reps=args.reps, aquecimento=args.aquecimento,
                        gpu=gpu, executaveis_cuda=[sha256(p) for p in (exe, exe_sem_fma) if p],
                        executaveis_seriais={f'{caso}_{lado}': sha256(p) for (caso, lado), p in seqs.items()})
    registro = json.dumps(identificacao, ensure_ascii=False, indent=2, sort_keys=True)
    if manifesto.exists():
        exigir(args.resume and manifesto.read_text(encoding='utf-8') == registro,
               'Plano/ambiente incompatível com a retomada. Escolha outro --csv.')
    else:
        exigir(not feitos, 'CSV anterior sem plano de retomada. Escolha outro --csv.')
        manifesto.parent.mkdir(parents=True, exist_ok=True)
        with manifesto.open('x', encoding='utf-8') as f:
            f.write(registro)
    exigir(set(feitos) <= set(identificacao['jobs']), 'Há execuções que não pertencem ao plano.')
    REF.mkdir(parents=True, exist_ok=True)
    for (caso, lado, _, _), digest in refs.items():
        ref = REF / f'sequencial_{caso}_{lado}.bin'
        exigir(ref.is_file() and sha256(ref) == digest, f'Referência ausente ou alterada: {ref}')
    jobs = [j for j in plano if j['run_id'] not in feitos]
    if jobs and not feitos:
        registrar_ambiente(args, plano, csv_path, exe, gpu)
    invalidos = sum(r['estado'] == 'medido' and
                    (r['config_ok'] != 'True' or (r['versao'] != 'cuda-sem-fma' and r['hash_ok'] != 'True'))
                    for r in feitos.values())
    if invalidos:
        print('A coleta contém medições inválidas. Investigue a divergência e use outro CSV.',
              file=sys.stderr)
        return 2
    pulados = [r['run_id'] for r in feitos.values() if r['estado'] == 'inviavel']
    for i, j in enumerate(jobs, 1):
        extra = f" k={j['sms']}" if j['sms'] else ''
        print(f"[{i}/{len(jobs)}] {j['experimento']:13s} {j['versao']:10s} {j['caso']:6s} {j['width']} "
              f"{j['kernel'] or '-'} {j['bloco'] or ''} f={j['faixas']}{extra} {j['fase']} n{j['rodada']}",
              flush=True)
        try:
            linha = executar(j, seqs.get((j['caso'], j['width'])),
                             exe_sem_fma if j['versao'] == 'cuda-sem-fma' else exe,
                             args, refs, gpu['sms'], destino_perfil)
            anexar(csv_path, linha)
            esperado = j['versao'] != 'cuda-sem-fma'  # a variante sem FMA pode divergir: é o objeto do experimento
            if linha['config_ok'] != 'True' or (esperado and linha['hash_ok'] != 'True'):
                print(f"  Coleta inválida: hash_ok={linha['hash_ok']} config_ok={linha['config_ok']}. "
                      f"CSV preservado: {csv_path}. Investigue antes de iniciar outra coleta.",
                      file=sys.stderr)
                return 2
            elif j['versao'] == 'cuda-sem-fma':
                print(f"  Sem FMA: {linha['pixels_divergentes'] or '?'} pixels divergentes "
                      f"({linha['percentual_divergente'] or '?'}%), hash igual ao sequencial: {linha['hash_ok']}")
            else:
                print(f"  OK: kernel={float(linha['tempo_kernel_s']):.6f}s total={float(linha['tempo_total_s']):.6f}s "
                      f"SHA-256={linha['hash'][:12]}")
        except ConfigInviavel as e:
            anexar(csv_path, {**j, 'estado': 'inviavel', 'motivo': str(e)})
            pulados.append(j['run_id'])
            print(f'  PULADO: configuração inviável nesta GPU ({e})')
        except (OSError, RuntimeError, subprocess.SubprocessError) as e:
            print(f'PAROU no job {j["run_id"]}: {e}', file=sys.stderr)
            print(f'CSV preservado: {csv_path} | use --resume após corrigir o problema', file=sys.stderr)
            return 1
    print(f'Finalizado. CSV: {csv_path} | execuções inválidas: 0'
          f' | puladas (inviáveis nesta GPU): {len(pulados)}')
    medidos_cuda = any(r['versao'] == 'cuda' and r['estado'] == 'medido' for r in feitos.values())
    medidos_cuda |= any(j['versao'] == 'cuda' and j['run_id'] not in pulados for j in jobs)
    if medidos_cuda:
        concluido.touch(exist_ok=True)
        return 0
    print('Nenhuma configuração CUDA da baseline foi medida.', file=sys.stderr)
    return 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError) as e:
        print(f'ERRO: {e}', file=sys.stderr)
        sys.exit(1)
