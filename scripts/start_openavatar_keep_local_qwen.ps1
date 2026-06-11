param(
    [int]$WaitSeconds = 420,
    [switch]$ShowGpu
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$DemoScript = Join-Path $ProjectRoot "debug_start_demo.py"

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python venv not found: $PythonExe"
}
if (-not (Test-Path -LiteralPath $DemoScript)) {
    throw "debug_start_demo.py not found: $DemoScript"
}

$listeners = Get-NetTCPConnection -LocalPort 8282,19091 -ErrorAction SilentlyContinue
if ($listeners) {
    Write-Host "Stopping only OpenAvatarChat listeners on 8282/19091..."
    $pids = $listeners | Select-Object -ExpandProperty OwningProcess -Unique
    foreach ($processId in $pids) {
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
    }
    Start-Sleep -Seconds 2
}

$remaining = Get-NetTCPConnection -LocalPort 8282,19091 -ErrorAction SilentlyContinue
if ($remaining) {
    $remaining | Format-Table
    throw "Cannot start while 8282/19091 are occupied."
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$OutLog = Join-Path $ProjectRoot "openavatar_realtime_${timestamp}.out.log"
$ErrLog = Join-Path $ProjectRoot "openavatar_realtime_${timestamp}.err.log"

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:NO_PROXY = "127.0.0.1,localhost"
$env:no_proxy = "127.0.0.1,localhost"
$env:HF_HOME = "G:\project\cache\huggingface"
$env:HUGGINGFACE_HUB_CACHE = "G:\project\cache\huggingface\hub"
$env:TRANSFORMERS_CACHE = "G:\project\cache\huggingface\transformers"
$env:TORCH_HOME = "G:\project\cache\torch"
$env:TMP = "G:\project\cache\tmp"
$env:TEMP = "G:\project\cache\tmp"

foreach ($path in @($env:HF_HOME, $env:HUGGINGFACE_HUB_CACHE, $env:TRANSFORMERS_CACHE, $env:TORCH_HOME, $env:TMP)) {
    New-Item -ItemType Directory -Force -Path $path | Out-Null
}

Write-Host "Starting OpenAvatarChat without stopping local Qwen service..."
Write-Host "stdout: $OutLog"
Write-Host "stderr: $ErrLog"

$process = Start-Process `
    -FilePath $PythonExe `
    -ArgumentList @("-u", "debug_start_demo.py") `
    -WorkingDirectory $ProjectRoot `
    -RedirectStandardOutput $OutLog `
    -RedirectStandardError $ErrLog `
    -WindowStyle Hidden `
    -PassThru

Write-Host "Started parent process: $($process.Id)"

$deadline = (Get-Date).AddSeconds($WaitSeconds)
$parentExitReported = $false
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2

    $listener = Get-NetTCPConnection -LocalPort 8282 -ErrorAction SilentlyContinue |
        Where-Object { $_.State -eq "Listen" }
    if ($listener) {
        Write-Host "OpenAvatarChat is listening on http://127.0.0.1:8282"
        if ($ShowGpu) {
            nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
        }
        return
    }

    if (-not $parentExitReported -and -not (Get-Process -Id $process.Id -ErrorAction SilentlyContinue)) {
        $parentExitReported = $true
        Write-Host "Parent process exited; waiting for spawned server process to bind 8282..."
    }
}

$listener = Get-NetTCPConnection -LocalPort 8282 -ErrorAction SilentlyContinue |
    Where-Object { $_.State -eq "Listen" }
if ($listener) {
    Write-Host "OpenAvatarChat is listening on http://127.0.0.1:8282"
    return
}

throw "OpenAvatarChat startup timeout."
