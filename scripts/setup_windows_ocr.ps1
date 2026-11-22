#requires -version 5.1
<#
Offline Urdu CNIC OCR Lab Windows setup, independent of SecureEntry.
Downloads only PUBLIC author model files/source and Python dependencies.
No person image, OCR output, complete CNIC or private address uploaded.
Run from repository root:
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup_windows_ocr.ps1 -WithUrdu
#>
[CmdletBinding()]
param([switch]$WithUrdu, [switch]$SkipTests)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Set-StrictMode -Version Latest
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location $root
Write-Host '=== OFFLINE OCR LAB WINDOWS SETUP ==='
Write-Host "Lab: $root"
Write-Host 'Independent lab. No SecureEntry files, server EXE or database modified.'
Write-Host 'The first installation needs internet for packages + PUBLIC model weights.'
Write-Host 'All CNIC OCR tests and image processing after installation are LOCAL ONLY.'

function RunChecked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')"
    }
}
function FindPython {
    $candidates = @(
        @{ exe = 'py'; args = @('-3.11') },
        @{ exe = 'py'; args = @('-3.12') },
        @{ exe = 'py'; args = @('-3.13') },
        @{ exe = 'python'; args = @() }
    )
    foreach ($candidate in $candidates) {
        if (-not (Get-Command $candidate.exe -ErrorAction SilentlyContinue)) { continue }
        $cmd = $candidate.exe
        $flags = @($candidate.args)
        try {
            & $cmd @flags -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) and sys.maxsize > 2**32 else 1)' 2>$null
            if ($LASTEXITCODE -eq 0) { return $candidate }
        } catch { }
    }
    throw '64-bit Python 3.11-3.13 not found. Install Python 3.11 x64 from python.org, check Add python to PATH or install the Python launcher, then rerun.'
}

function DownloadAuthorFile([string]$Url, [string]$Target, [long]$MinSize) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Target) | Out-Null
    if ((Test-Path $Target) -and ((Get-Item $Target).Length -ge $MinSize)) {
        Write-Host "Existing public model/config found: $Target"
        return
    }
    $temp = "$Target.partial"
    Remove-Item $temp -Force -ErrorAction SilentlyContinue
    Write-Host "Downloading public file from official publisher: $Url"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $Url -OutFile $temp -MaximumRedirection 10
        if (-not (Test-Path $temp) -or (Get-Item $temp).Length -lt $MinSize) {
            throw "Download is missing or too small: $Url"
        }
        Move-Item -LiteralPath $temp -Destination $Target -Force
    }
    finally { Remove-Item $temp -Force -ErrorAction SilentlyContinue }
}

$python = FindPython
Write-Host "Python launcher: $($python.exe) $($python.args -join ' ')"
$venvPython = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPython)) {
    Write-Host 'Creating isolated virtual Python environment (.venv)...'
    $launcher = [string]$python.exe
    $launcherArgs = @($python.args)
    & $launcher @launcherArgs -m venv '.venv'
    if ($LASTEXITCODE -ne 0) { throw 'Could not create virtual Python environment' }
}
if (-not (Test-Path $venvPython)) { throw 'Virtual environment Python missing' }
RunChecked $venvPython @('-m','pip','install','--upgrade','pip')
RunChecked $venvPython @('-m','pip','install','numpy','pillow','onnxruntime','pyyaml')
$onnxPath = Join-Path $root 'models\ppocrv5-english\inference.onnx'
$yamlPath = Join-Path $root 'models\ppocrv5-english\inference.yml'
$repoURL = 'https://huggingface.co/PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx/resolve/main'
DownloadAuthorFile "$repoURL/inference.onnx" $onnxPath 6000000
DownloadAuthorFile "$repoURL/inference.yml" $yamlPath 3000
RunChecked $venvPython @('front_ppocrv5_english_onnx.py','--doctor')

Write-Host 'Preparing local Pakistan Geo SQLite...'
RunChecked $venvPython @('geo_sqlite.py','init')
RunChecked $venvPython @('geo_sqlite.py','stats')

if ($WithUrdu) {
    Write-Host 'Installing UTRNet-Small Urdu RESEARCH dependencies (CPU only).'
    Write-Host 'UTRNet model is noncommercial research licensed; not approved for SecureEntry deployment.'
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw 'Git is needed for official UTRNet source. Install Git for Windows.'
    }
    RunChecked $venvPython @('-m','pip','install','torch','torchvision','--index-url','https://download.pytorch.org/whl/cpu')
    RunChecked $venvPython @('-m','pip','install','gdown','einops','opencv-python-headless')
    $upstream = Join-Path $root 'models\upstream\UTRNet'
    if (-not (Test-Path (Join-Path $upstream 'model.py'))) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $upstream) -Force | Out-Null
        if (Test-Path $upstream) {
            throw 'Existing upstream directory is incomplete; inspect it before reinstalling.'
        }
        RunChecked 'git' @('clone','--depth','1',
            'https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition.git',
            $upstream)
    }
    $small = Join-Path $root 'models\utrnet-small\best_norm_ED.pth'
    New-Item -ItemType Directory -Path (Split-Path -Parent $small) -Force | Out-Null
    if (-not (Test-Path $small) -or (Get-Item $small).Length -lt 40000000) {
        Write-Host 'Downloading only public author UTRNet-Small checkpoint (~43MB)...'
        RunChecked $venvPython @('-m','gdown','https://drive.google.com/uc?id=185hvyFRfGxe4ohV-oafy_GXnl895hxtY','-O',$small)
        if ((Get-Item $small).Length -lt 40000000) {
            throw 'Author checkpoint download incomplete.'
        }
    }
    RunChecked $venvPython @('-c',
        "import torch, einops; from pathlib import Path; from utrnet_large_infer import glyphs_from_file; print('UTRNet Windows PyTorch CPU OK:',torch.__version__); print('Author glyphs:',len(glyphs_from_file(Path('models/upstream/UTRNet/UrduGlyphs.txt'))))")
    Write-Host 'UTRNet-Small installed for offline back-side Urdu LINE crops.'
}

if (-not $SkipTests) {
    Write-Host 'Running local synthetic tests; no private images used.'
    RunChecked $venvPython @('-m','unittest','discover','-s','tests','-p','test_geo*.py','-v')
    RunChecked $venvPython @('-m','unittest','discover','-s','tests','-p','test_front_ppocrv5_english.py','-v')
}
Write-Host '=== WINDOWS OCR LAB READY ==='
Write-Host 'Front field OCR doctor: .venv\Scripts\python.exe front_ppocrv5_english_onnx.py --doctor'
Write-Host 'Front image crop example: .venv\Scripts\python.exe front_ppocrv5_english_onnx.py --name "PATH_TO_NAME_CROP.png" --show-text'
Write-Host 'Back Urdu line example: .venv\Scripts\python.exe utrnet_small_infer.py --line "PATH_TO_BACK_LINE.png" --img-width 400 --mode official --threads 4 --show-text'
Write-Host 'All files and SQLite stored only in this independent lab folder.'
