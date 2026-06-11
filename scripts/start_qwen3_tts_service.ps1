param(
    [string]$VenvPath = "G:\project\venvs\qwen3-tts",
    [string]$RepoDir = "G:\project\model\Qwen3-TTS-main\Qwen3-TTS-main",
    [string]$ModelDir = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    [string]$Mode = "custom_voice",
    [string]$Speaker = "Vivian",
    [string]$HostName = "127.0.0.1",
    [int]$Port = 19091,
    [string]$Device = "cuda:0",
    [string]$DType = "bfloat16",
    [string]$Attention = "sdpa"
)

$ErrorActionPreference = "Stop"

$env:PIP_CACHE_DIR = "G:\project\cache\pip"
$env:HF_HOME = "G:\project\cache\huggingface"
$env:HUGGINGFACE_HUB_CACHE = "G:\project\cache\huggingface\hub"
Remove-Item Env:TRANSFORMERS_CACHE -ErrorAction SilentlyContinue
$env:MODELSCOPE_CACHE = "G:\project\cache\modelscope"
$env:TORCH_HOME = "G:\project\cache\torch"
$env:TEMP = "G:\project\cache\tmp"
$env:TMP = "G:\project\cache\tmp"

New-Item -ItemType Directory -Force -Path $env:PIP_CACHE_DIR | Out-Null
New-Item -ItemType Directory -Force -Path $env:HF_HOME | Out-Null
New-Item -ItemType Directory -Force -Path $env:HUGGINGFACE_HUB_CACHE | Out-Null
New-Item -ItemType Directory -Force -Path $env:MODELSCOPE_CACHE | Out-Null
New-Item -ItemType Directory -Force -Path $env:TORCH_HOME | Out-Null
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

$PythonExe = Join-Path $VenvPath "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) {
    throw "Qwen3-TTS service venv not found: $PythonExe. Run scripts\install_qwen3_tts_service_env.ps1 first."
}
if (-not (Test-Path -LiteralPath $RepoDir)) {
    throw "Qwen3-TTS repo not found: $RepoDir"
}

$env:QWEN3_TTS_REPO_DIR = $RepoDir
$env:QWEN3_TTS_MODEL_DIR = $ModelDir
$env:QWEN3_TTS_MODE = $Mode
$env:QWEN3_TTS_SPEAKER = $Speaker
$env:QWEN3_TTS_DEVICE = $Device
$env:QWEN3_TTS_DTYPE = $DType
$env:QWEN3_TTS_ATTN_IMPLEMENTATION = $Attention
$env:QWEN3_TTS_LANGUAGE = "Chinese"
$env:QWEN3_TTS_WARMUP_TEXT = ([char]0x6536).ToString() + ([char]0x5230).ToString() + ([char]0x3002).ToString()

Set-Location (Split-Path -Parent $PSScriptRoot)
& $PythonExe scripts\local_qwen3_tts_service.py --host $HostName --port $Port
