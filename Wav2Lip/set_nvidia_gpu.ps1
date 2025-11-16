# PowerShell script to set environment variables for NVIDIA GPU usage
# Run this before executing Wav2Lip scripts

Write-Host "Setting up NVIDIA GPU environment..." -ForegroundColor Cyan

# Set CUDA visible devices (if you have multiple GPUs, specify which one)
# Uncomment and modify if needed:
# $env:CUDA_VISIBLE_DEVICES = "0"

# Set OpenMP to avoid Intel conflicts
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

# Verify CUDA
Write-Host "`nChecking CUDA availability..." -ForegroundColor Yellow
python -c "import torch; print('CUDA Available:', torch.cuda.is_available()); print('Device Count:', torch.cuda.device_count() if torch.cuda.is_available() else 0); [print(f'Device {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else print('No CUDA devices found')"

Write-Host "`nEnvironment configured for NVIDIA GPU usage." -ForegroundColor Green
Write-Host "You can now run your Wav2Lip scripts." -ForegroundColor Green

