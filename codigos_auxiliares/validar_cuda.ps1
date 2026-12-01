param(
    [ValidateRange(1, 256)]
    [int]$Faixas = 16
)

$ErrorActionPreference = 'Stop'

function Invoke-Verificado {
    param([string]$Programa, [string[]]$Argumentos = @())
    & $Programa @Argumentos
    if ($LASTEXITCODE -ne 0) { throw "$Programa retornou $LASTEXITCODE" }
}

$valid = (New-Item -ItemType Directory -Path "output/validacao_$(Get-Date -Format yyyyMMdd_HHmmss_fff)").FullName
$cuda = (Resolve-Path output/exe/mandelbrot_cuda.exe).Path
$semFma = (Resolve-Path output/exe/mandelbrot_cuda_sem_fma.exe).Path
$ret = Join-Path $valid 'serial_ret.exe'
$obj = Join-Path $valid 'serial_ret.obj'
Invoke-Verificado cl @('/nologo','/O2','/openmp','/fp:strict','/std:c11','/DWIDTH=127','/DHEIGHT=95','src/mandelbrot_sequencial.c',"/Fe$ret","/Fo$obj")

foreach ($caso in 'ret','padrao','zoom') {
    $dir = (New-Item -ItemType Directory -Path (Join-Path $valid $caso)).FullName
    $regiao = $caso
    $dimensoes = @('--faixas',$Faixas)
    if ($caso -eq 'ret') {
        $serial = $ret
        $regiao = 'padrao'
        $dimensoes = @('--width','127','--height','95','--faixas','3')
    } else {
        $serial = (Resolve-Path "output/exe/sequencial_$($caso)_4096.exe").Path
    }

    Push-Location $dir
    try {
        Invoke-Verificado $serial
        $hashSerial = (Get-FileHash mandelbrot_sequencial.bin -Algorithm SHA256).Hash
        foreach ($k in 'pixel','dinamico','realocacao') {
            Invoke-Verificado $cuda (@('--caso',$regiao,'--kernel',$k,'--bloco','32x8','--repeticoes','1','--aquecimento','0','--referencia','mandelbrot_sequencial.bin','--saida',"cuda_$k") + $dimensoes)
            if ((Get-FileHash "cuda_$k.bin" -Algorithm SHA256).Hash -ne $hashSerial) {
                throw "Matrizes diferentes em $caso/$k"
            }
        }
        if ($caso -ne 'ret') {
            Invoke-Verificado $semFma @('--caso',$caso,'--bloco','32x8','--faixas',$Faixas,'--repeticoes','1','--aquecimento','0','--saida','cuda-sem-fma')
        }
    } finally {
        Pop-Location
    }

    if ($caso -ne 'ret') {
        Invoke-Verificado python @('codigos_auxiliares/validar_professor.py','--caso',$caso,
            '--sequencial',"$dir/mandelbrot_sequencial.bin",
            '--cuda',"$dir/cuda_pixel.bin",'--cuda',"$dir/cuda_dinamico.bin",
            '--cuda',"$dir/cuda_realocacao.bin",'--cuda',"$dir/cuda-sem-fma.bin",
            '--saida',"$dir/validacao.md")
    }
}

Write-Host "Validacao concluida. Resultados: $valid"
