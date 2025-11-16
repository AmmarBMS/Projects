@echo off
REM Batch script to set environment variables for NVIDIA GPU usage
REM Run this before executing Wav2Lip scripts

echo Setting up NVIDIA GPU environment...

REM Set OpenMP to avoid Intel conflicts
set KMP_DUPLICATE_LIB_OK=TRUE

REM Set CUDA visible devices (uncomment if you have multiple GPUs)
REM set CUDA_VISIBLE_DEVICES=0

echo.
echo Environment configured for NVIDIA GPU usage.
echo You can now run your Wav2Lip scripts.
echo.

