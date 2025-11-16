# PowerShell script to run Text-to-LipSync
# Usage: .\run_text_to_lipsync.ps1 -Text "Your text here" -Face "video.mp4"

param(
    [Parameter(Mandatory=$true)]
    [string]$Text,
    
    [Parameter(Mandatory=$true)]
    [string]$Face,
    
    [string]$Checkpoint = "checkpoints/checkpoints/Wav2Lip-SD-GAN.pt",
    
    [string]$Outfile = "results/text_to_lipsync_output.mp4",
    
    [string]$TTSLibrary = "",
    
    [switch]$InstallTTS
)

Write-Host ""
Write-Host "Text-to-LipSync Pipeline" -ForegroundColor Cyan
Write-Host "========================" -ForegroundColor Cyan
Write-Host ""

# Check if face file exists
if (-not (Test-Path $Face)) {
    Write-Host "Error: Face video/image not found: $Face" -ForegroundColor Red
    exit 1
}

# Check if checkpoint exists
if (-not (Test-Path $Checkpoint)) {
    Write-Host "Error: Checkpoint not found: $Checkpoint" -ForegroundColor Red
    exit 1
}

Write-Host "Text: $Text" -ForegroundColor Green
Write-Host "Face: $Face" -ForegroundColor Green
Write-Host "Checkpoint: $Checkpoint" -ForegroundColor Green
Write-Host "Output: $Outfile" -ForegroundColor Green
Write-Host ""

# Build command
$cmdArgs = @(
    "text_to_lipsync.py",
    "--text", "`"$Text`"",
    "--face", "`"$Face`"",
    "--checkpoint_path", "`"$Checkpoint`"",
    "--outfile", "`"$Outfile`""
)

if ($TTSLibrary) {
    $cmdArgs += "--tts_library", $TTSLibrary
}

if ($InstallTTS) {
    $cmdArgs += "--install_tts"
}

# Run the script
Write-Host "Starting Text-to-LipSync..." -ForegroundColor Yellow
Write-Host ""

python $cmdArgs

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "Success! Lip-synced video created!" -ForegroundColor Green
    Write-Host "Output: $Outfile" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "Error: Process failed with exit code $LASTEXITCODE" -ForegroundColor Red
    exit $LASTEXITCODE
}

