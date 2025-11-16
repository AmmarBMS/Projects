# PowerShell script to run Wav2Lip inference
# Example usage:
# .\run_inference.ps1 -Checkpoint "checkpoints/wav2lip_gan.pth" -Face "input_video.mp4" -Audio "input_audio.wav"

param(
    [Parameter(Mandatory=$true)]
    [string]$Checkpoint,
    
    [Parameter(Mandatory=$true)]
    [string]$Face,
    
    [Parameter(Mandatory=$true)]
    [string]$Audio,
    
    [string]$Outfile = "results/result_voice.mp4"
)

Write-Host ""
Write-Host "Wav2Lip Inference Script" -ForegroundColor Cyan
Write-Host "========================" -ForegroundColor Cyan
Write-Host ""

# Check if files exist
if (-not (Test-Path $Checkpoint)) {
    Write-Host "Error: Checkpoint file not found: $Checkpoint" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $Face)) {
    Write-Host "Error: Face video/image not found: $Face" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $Audio)) {
    Write-Host "Error: Audio file not found: $Audio" -ForegroundColor Red
    exit 1
}

Write-Host "Checkpoint: $Checkpoint" -ForegroundColor Green
Write-Host "Face: $Face" -ForegroundColor Green
Write-Host "Audio: $Audio" -ForegroundColor Green
Write-Host "Output: $Outfile" -ForegroundColor Green
Write-Host ""

# Create results directory if it doesn't exist
$resultsDir = Split-Path -Parent $Outfile
if ($resultsDir -and -not (Test-Path $resultsDir)) {
    New-Item -ItemType Directory -Path $resultsDir -Force | Out-Null
}

# Run inference
Write-Host "Starting inference..." -ForegroundColor Yellow
python inference.py --checkpoint_path $Checkpoint --face $Face --audio $Audio --outfile $Outfile

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Success! Output saved to: $Outfile" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "Error: Inference failed with exit code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}

