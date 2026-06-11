param(
    [int]$WaitSeconds = 420,
    [switch]$NoStart,
    [switch]$ShowGpu
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$StopScript = Join-Path $PSScriptRoot "stop_openavatar_process_tree.ps1"
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$DemoScript = Join-Path $ProjectRoot "debug_start_demo.py"

if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python venv not found: $PythonExe"
}
if (-not (Test-Path -LiteralPath $DemoScript)) {
    throw "debug_start_demo.py not found: $DemoScript"
}

Write-Host "Cleaning stale OpenAvatarChat processes and ports..."
& $StopScript -ShowGpu:$ShowGpu

$listeners = Get-NetTCPConnection -LocalPort 8282,19091 -ErrorAction SilentlyContinue
if ($listeners) {
    Write-Host "Ports are still occupied after cleanup:"
    $listeners | Format-Table
    throw "Cannot start while ports 8282/19091 are occupied."
}

if ($NoStart) {
    Write-Host "Cleanup finished. NoStart was set, so service was not launched."
    return
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$OutLog = Join-Path $ProjectRoot "openavatar_realtime_${timestamp}.out.log"
$ErrLog = Join-Path $ProjectRoot "openavatar_realtime_${timestamp}.err.log"

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

Write-Host "Starting OpenAvatarChat..."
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
$lastStatusAt = Get-Date
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2

    $running = Get-Process -Id $process.Id -ErrorAction SilentlyContinue
    if (-not $running) {
        Write-Host "OpenAvatarChat parent process exited before port 8282 became ready."
        if (Test-Path -LiteralPath $ErrLog) {
            Write-Host "Last stderr lines:"
            Get-Content -LiteralPath $ErrLog -Tail 80
        }
        throw "OpenAvatarChat failed to start."
    }

    $listener = Get-NetTCPConnection -LocalPort 8282 -ErrorAction SilentlyContinue |
        Where-Object { $_.State -eq "Listen" }
    $httpReady = $false
    try {
        $response = Invoke-WebRequest -Uri "http://127.0.0.1:8282/" -UseBasicParsing -TimeoutSec 2
        $httpReady = $response.StatusCode -ge 200 -and $response.StatusCode -lt 500
    } catch {
        $httpReady = $false
    }
    if ($listener -or $httpReady) {
        Write-Host "OpenAvatarChat is listening on http://127.0.0.1:8282"
        if ($ShowGpu) {
            nvidia-smi --query-gpu=memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
        }
        return
    }

    if (((Get-Date) - $lastStatusAt).TotalSeconds -ge 20) {
        $lastStatusAt = Get-Date
        Write-Host "Still starting. PyTorch/LiteAvatar cold start can take a few minutes on this machine..."
    }
}

Write-Host "OpenAvatarChat did not listen on 8282 within $WaitSeconds seconds."
Write-Host "Check logs:"
Write-Host $OutLog
Write-Host $ErrLog
throw "Startup timeout."
