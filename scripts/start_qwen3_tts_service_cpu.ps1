param(
    [string]$VenvPath = "G:\project\venvs\qwen3-tts",
    [string]$RepoDir = "G:\project\model\Qwen3-TTS-main\Qwen3-TTS-main",
    [string]$ModelDir = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    [string]$Mode = "custom_voice",
    [string]$Speaker = "Vivian",
    [string]$HostName = "127.0.0.1",
    [int]$Port = 19091
)

$ErrorActionPreference = "Stop"

& (Join-Path $PSScriptRoot "start_qwen3_tts_service.ps1") `
    -VenvPath $VenvPath `
    -RepoDir $RepoDir `
    -ModelDir $ModelDir `
    -Mode $Mode `
    -Speaker $Speaker `
    -HostName $HostName `
    -Port $Port `
    -Device "cpu" `
    -DType "float32" `
    -Attention "sdpa"
