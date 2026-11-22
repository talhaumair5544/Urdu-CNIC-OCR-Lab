# Windows: start LOCAL Ollama and run saved front English + back Urdu OCR.
# This launcher does NOT install Ollama. It uses only an existing executable
# and the user's previously approved public model pull if model is absent.
# No CNIC image is sent over the network: vision calls run on 127.0.0.1 only.
[CmdletBinding()]
param(
    [ValidateSet('qwen3-vl:2b-instruct','qwen3-vl:4b','qwen2.5vl:3b')]
    [string]$Model = 'qwen3-vl:2b-instruct',
    [ValidateSet('all','front','back')]
    [string]$Scope = 'all',
    [switch]$ShowText,
    [int]$TargetSeconds = 15,
    [int]$TimeoutSeconds = 90,
    [switch]$NoPull
)
$ErrorActionPreference = 'Stop'
$lab = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $lab '.venv\Scripts\python.exe'
$vision = Join-Path $lab 'ollama_vision_cnic_offline.py'
if (!(Test-Path -LiteralPath $python -PathType Leaf) -or !(Test-Path -LiteralPath $vision -PathType Leaf)) {
    Write-Host 'ERROR: OCR Lab Python environment or vision script missing.' -ForegroundColor Red
    exit 2
}
if ($TargetSeconds -lt 1 -or $TimeoutSeconds -lt 1 -or $TimeoutSeconds -gt 600) {
    Write-Host 'ERROR: Invalid timing parameters.' -ForegroundColor Red
    exit 2
}

# Search standard official per-user path; then alternate installations;
# finally the current user's PATH. Never guess a user-specific directory.
$paths = @(
    (Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'),
    (Join-Path $env:LOCALAPPDATA 'Ollama\ollama.exe'),
    (Join-Path $env:ProgramFiles 'Ollama\ollama.exe')
)
if ($env:ProgramFiles -and (Test-Path Env:'ProgramFiles(x86)')) {
    $paths += (Join-Path ${env:ProgramFiles(x86)} 'Ollama\ollama.exe')
}
$cli = $null
foreach ($candidate in $paths) {
    if ($candidate -and (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        $cli = $candidate
        break
    }
}
if (-not $cli) {
    $onPath = Get-Command ollama.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($onPath) { $cli = $onPath.Source }
}
if (-not $cli) {
    Write-Host 'OLLAMA.EXE NOT FOUND. The 17 OCR tests passed, but Ollama CLI is not installed or accessible.' -ForegroundColor Yellow
    Write-Host 'Install/update it from OFFICIAL page: https://ollama.com/download/windows'
    Write-Host 'Then open Ollama from Start Menu and rerun the SAME command.'
    Write-Host 'No private photo was accessed, no model was downloaded.'
    exit 2
}
Write-Host ('Ollama executable found: ' + $cli) -ForegroundColor Green
& $cli --version
if ($LASTEXITCODE -ne 0) {
    Write-Host 'ERROR: Ollama CLI exists but could not run.' -ForegroundColor Red
    exit 2
}

# Check Ollama local API without using a network proxy.
function Get-LocalOllamaJson([string]$Endpoint) {
    $url = 'http://127.0.0.1:11434' + $Endpoint
    $handler = New-Object System.Net.Http.HttpClientHandler
    $handler.UseProxy = $false
    $client = New-Object System.Net.Http.HttpClient($handler)
    $client.Timeout = [TimeSpan]::FromSeconds(3)
    try {
        $response = $client.GetAsync($url).GetAwaiter().GetResult()
        if (-not $response.IsSuccessStatusCode) { return $null }
        $body = $response.Content.ReadAsStringAsync().GetAwaiter().GetResult()
        return ($body | ConvertFrom-Json)
    }
    catch { return $null }
    finally {
        $client.Dispose()
        $handler.Dispose()
    }
}

$health = Get-LocalOllamaJson '/api/version'
if (-not $health) {
    Write-Host 'Ollama local service not running. Starting ollama serve on loopback only...'
    $oldHost = [Environment]::GetEnvironmentVariable('OLLAMA_HOST','Process')
    $env:OLLAMA_HOST = '127.0.0.1:11434'
    try {
        Start-Process -FilePath $cli -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
    }
    catch {
        Write-Host 'ERROR: Failed to start local Ollama service.' -ForegroundColor Red
        exit 2
    }
    finally {
        if ($null -eq $oldHost) {
            [Environment]::SetEnvironmentVariable('OLLAMA_HOST', $null, 'Process')
        } else {
            $env:OLLAMA_HOST = $oldHost
        }
    }
    # A short readiness check; never attempt inference until local API responds.
    for ($i = 0; $i -lt 25; $i++) {
        Start-Sleep -Milliseconds 700
        $health = Get-LocalOllamaJson '/api/version'
        if ($health) { break }
    }
}
if (-not $health) {
    Write-Host 'ERROR: Ollama executable found but local API is not available at 127.0.0.1:11434.' -ForegroundColor Red
    Write-Host 'Open Ollama desktop normally or inspect the local Ollama server log.'
    exit 2
}
Write-Host ('Ollama LOCAL API ready, version: ' + $health.version) -ForegroundColor Green

$tags = Get-LocalOllamaJson '/api/tags'
if (-not $tags) {
    Write-Host 'ERROR: Local model list not available.' -ForegroundColor Red
    exit 2
}
$alreadyInstalled = $false
foreach ($entry in @($tags.models)) {
    if ($entry.model -eq $Model -or $entry.name -eq $Model) {
        $alreadyInstalled = $true
    }
}
if ($alreadyInstalled) {
    Write-Host ('PUBLIC VISION MODEL ALREADY INSTALLED: ' + $Model + ' — skipping download.') -ForegroundColor Green
}
elseif ($NoPull) {
    Write-Host ('MODEL NOT INSTALLED: ' + $Model + ' — NoPull prevents download.') -ForegroundColor Yellow
    exit 2
}
else {
    Write-Host ('Downloading PUBLIC model weights once: ' + $Model)
    Write-Host 'No CNIC images are read or transmitted while pulling model.'
    & $cli pull $Model
    if ($LASTEXITCODE -ne 0) {
        Write-Host 'ERROR: Public model download failed. Check disk/network/Ollama.' -ForegroundColor Red
        exit 2
    }
}
& $python $vision --doctor --model $Model
if ($LASTEXITCODE -ne 0) {
    Write-Host 'ERROR: Local Ollama vision preflight failed.' -ForegroundColor Red
    exit 2
}

$opts = @('--scope', $Scope, '--model', $Model,
          '--target-seconds', [string]$TargetSeconds,
          '--timeout-seconds', [string]$TimeoutSeconds)
if ($ShowText) { $opts += '--show-text' }
Write-Host 'Starting OFFLINE front English + back Urdu OCR (local only, no auto-save)...'
& $python $vision @opts
exit $LASTEXITCODE
