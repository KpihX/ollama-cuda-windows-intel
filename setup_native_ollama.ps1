# Configure native Ollama (tray, :11434) for NVIDIA CUDA on hybrid laptops.
# Usage: powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Labs\ollama-cuda\setup_native_ollama.ps1"

$ErrorActionPreference = "Stop"
$LabRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$LogDir = Join-Path $LabRoot "logs"
$AssetsDir = Join-Path $LabRoot "assets"
$OllamaDir = Join-Path $env:LOCALAPPDATA "Programs\Ollama"
$OllamaTray = Join-Path $OllamaDir "ollama app.exe"
$ServerLog = Join-Path $env:LOCALAPPDATA "Ollama\server.log"
$BenchScript = Join-Path $LabRoot "bench_vision.py"
$DownloadScript = Join-Path $LabRoot "download_assets.py"

New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

function Set-OllamaUserEnv {
    param([string]$Name, [string]$Value)
    [System.Environment]::SetEnvironmentVariable($Name, $Value, "User")
    Write-Host "  User env: $Name=$Value"
}

Write-Step "1/5 Set User environment (native Ollama :11434)"
Set-OllamaUserEnv "OLLAMA_LLM_LIBRARY" "cuda_v13"
Set-OllamaUserEnv "OLLAMA_VULKAN" "0"
Set-OllamaUserEnv "OLLAMA_FLASH_ATTENTION" "1"
Set-OllamaUserEnv "OLLAMA_CONTEXT_LENGTH" "8192"

Write-Step "2/5 Restart Ollama tray so env vars apply"
if (-not (Test-Path $OllamaTray)) {
    throw "Ollama tray not found: $OllamaTray"
}
Get-Process -Name "ollama", "ollama app" -ErrorAction SilentlyContinue | Stop-Process -Force
Start-Sleep -Seconds 3
Start-Process -FilePath $OllamaTray -WindowStyle Hidden
Write-Host "  Started tray: $OllamaTray - waiting for :11434 ..."
$ready = $false
for ($i = 0; $i -lt 45; $i++) {
    try {
        Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/version" -TimeoutSec 3 | Out-Null
        $ready = $true
        break
    } catch {
        Start-Sleep -Seconds 2
    }
}
if (-not $ready) {
    throw "Ollama did not become ready on :11434 within 90s."
}

Write-Step "3/5 Probe backend (CUDA0 in server log)"
Start-Sleep -Seconds 4
if (Test-Path $ServerLog) {
    $cudaLine = (Get-Content $ServerLog -Tail 80) | Where-Object { $_ -match "library=CUDA.*CUDA0" } | Select-Object -Last 1
    if ($cudaLine) {
        Write-Host "  OK: $cudaLine" -ForegroundColor Green
    } else {
        Write-Host "  WARN: CUDA0 not in recent server.log tail."
    }
}

Write-Step "4/5 Ensure bench assets"
$assetCount = (Get-ChildItem -Path $AssetsDir -Include *.jpg, *.png -File -ErrorAction SilentlyContinue).Count
if ($assetCount -lt 1) {
    python $DownloadScript
} else {
    Write-Host "  assets/ OK ($assetCount images)"
}

Write-Step "5/5 Vision bench (describe images)"
try {
    $ollamaVersion = (ollama --version 2>&1) -replace "^ollama version is ", ""
    Write-Host "  Ollama version: $ollamaVersion"
} catch {
    Write-Host "  WARN: ollama --version failed"
}
python $BenchScript
if ($LASTEXITCODE -ne 0) {
    throw "Bench failed. See latest logs/bench-vision-*.jsonl"
}
$latestJsonl = Get-ChildItem -Path $LogDir -Filter "bench-vision-*.jsonl" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1

Write-Host ""
Write-Host "  CUDA User env persisted. Tray uses it on every restart."
Write-Host "  README: $LabRoot\README.md"
if ($latestJsonl) {
    Write-Host "  JSONL: $($latestJsonl.FullName)"
}
