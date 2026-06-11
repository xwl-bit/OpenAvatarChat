param(
    [string]$ModelId = "Qwen/Qwen2.5-0.5B-Instruct",
    [string]$ServedName = "qwen-local-fallback",
    [int]$Port = 18080,
    [string]$CacheRoot = "G:\project\cache",
    [ValidateSet("cpu", "cuda")]
    [string]$Device = "cpu"
)

$ErrorActionPreference = "Stop"

Set-Location (Split-Path -Parent $PSScriptRoot)

$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:HUGGINGFACE_HUB_CACHE = Join-Path $CacheRoot "huggingface\hub"
$env:TRANSFORMERS_CACHE = Join-Path $CacheRoot "huggingface\transformers"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:TMP = Join-Path $CacheRoot "tmp"
$env:TEMP = Join-Path $CacheRoot "tmp"

foreach ($path in @($env:HF_HOME, $env:HUGGINGFACE_HUB_CACHE, $env:TRANSFORMERS_CACHE, $env:TORCH_HOME, $env:TMP)) {
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}

$existing = Get-NetTCPConnection -LocalPort $Port -ErrorAction SilentlyContinue
if ($existing) {
    $pids = $existing | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($processId in $pids) {
        Write-Host "Stopping existing local Qwen service process $processId on port $Port"
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 1
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outLog = "local_qwen_llm_${timestamp}.out.log"
$errLog = "local_qwen_llm_${timestamp}.err.log"

$args = @(
    "-u",
    "scripts\local_qwen_llm_service.py",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "--model-id", $ModelId,
    "--served-name", $ServedName,
    "--cache-root", $CacheRoot,
    "--device", $Device
)

$process = Start-Process `
    -FilePath ".\.venv\Scripts\python.exe" `
    -ArgumentList $args `
    -PassThru `
    -WindowStyle Hidden `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog

Write-Host "Started local Qwen LLM service PID: $($process.Id)"
Write-Host "Model: $ModelId"
Write-Host "Served name: $ServedName"
Write-Host "Cache root: $CacheRoot"
Write-Host "stdout: $((Resolve-Path $outLog).Path)"
Write-Host "stderr: $((Resolve-Path $errLog).Path)"

for ($i = 0; $i -lt 240; $i++) {
    if ($process.HasExited) {
        Write-Host "Local Qwen service exited before becoming ready."
        if (Test-Path $errLog) {
            Get-Content -LiteralPath $errLog -Tail 80
        }
        throw "Local Qwen service failed to start."
    }
    try {
        $health = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
        Write-Host "Local Qwen service ready:"
        $health | ConvertTo-Json -Compress
        exit 0
    } catch {
        if (($i % 10) -eq 0) {
            Write-Host "Waiting for local Qwen service to load model..."
        }
        Start-Sleep -Seconds 2
    }
}

throw "Local Qwen service did not become ready in time."
