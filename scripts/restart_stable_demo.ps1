$ErrorActionPreference = "Stop"

Set-Location "G:\project\OpenAvatarChat-recursive"
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HOME = "G:\project\cache\hf"
$env:TRANSFORMERS_CACHE = "G:\project\cache\hf\transformers"
$env:HF_HUB_CACHE = "G:\project\cache\hf\hub"
$env:MODELSCOPE_CACHE = "G:\project\cache\modelscope"

$logDir = "G:\project\OpenAvatarChat-recursive\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null

$oldPids = Get-NetTCPConnection -LocalPort 8282 -ErrorAction SilentlyContinue |
    Select-Object -ExpandProperty OwningProcess -Unique
if ($oldPids) {
    Stop-Process -Id $oldPids -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

$out = Join-Path $logDir "stable_demo.out.log"
$err = Join-Path $logDir "stable_demo.err.log"
Remove-Item -LiteralPath $out, $err -Force -ErrorAction SilentlyContinue

$proc = Start-Process `
    -FilePath "G:\project\OpenAvatarChat-recursive\.venv\Scripts\python.exe" `
    -ArgumentList "-u", "debug_start_demo.py" `
    -WorkingDirectory "G:\project\OpenAvatarChat-recursive" `
    -WindowStyle Hidden `
    -RedirectStandardOutput $out `
    -RedirectStandardError $err `
    -PassThru

Write-Host "OpenAvatarChat started. PID=$($proc.Id)"
Write-Host "Open http://127.0.0.1:8282/ui/index.html"
Write-Host "Logs:"
Write-Host "  $out"
Write-Host "  $err"
