# Start ANA AI Receptionist (Ollama + FastAPI)
$ErrorActionPreference = "Stop"

# Start Ollama if not already listening on 11434
$ollamaRunning = $false
try {
    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 -UseBasicParsing
    if ($resp.StatusCode -eq 200) { $ollamaRunning = $true }
} catch {}

if (-not $ollamaRunning) {
    Write-Host "Starting Ollama server in background..."
    $env:OLLAMA_HOST = "127.0.0.1:11434"
    $env:OLLAMA_MAX_LOADED_MODELS = "1"
    $env:OLLAMA_FLASH_ATTENTION = "1"
    $env:OLLAMA_KV_CACHE_TYPE = "q8_0"
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 2
}

$env:ANA_PRELOAD = "1"
Write-Host "Starting ANA AI Receptionist at http://127.0.0.1:8020 ..."
& ".\venv\Scripts\python.exe" main.py
