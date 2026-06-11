param(
    [string]$VenvPath = "G:\project\venvs\qwen3-tts",
    [string]$RepoDir = "G:\project\model\Qwen3-TTS-main\Qwen3-TTS-main",
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu128"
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

if (-not (Test-Path -LiteralPath $RepoDir)) {
    throw "Qwen3-TTS repo not found: $RepoDir"
}

if (-not (Test-Path -LiteralPath $VenvPath)) {
    python -m venv $VenvPath
}

$PythonExe = Join-Path $VenvPath "Scripts\python.exe"

& $PythonExe -m pip install --upgrade pip setuptools wheel
& $PythonExe -m pip install torch torchaudio --index-url $TorchIndexUrl
& $PythonExe -m pip install -e $RepoDir fastapi uvicorn soundfile

& $PythonExe -c "import sys, transformers, accelerate, torch, qwen_tts; print('python', sys.executable); print('transformers', transformers.__version__); print('accelerate', accelerate.__version__); print('torch', torch.__version__); print('qwen_tts', qwen_tts.__file__)"
