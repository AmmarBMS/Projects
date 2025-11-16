@echo off
REM Example script to run Wav2Lip inference
REM Replace the paths below with your actual file paths

REM Example usage:
REM python inference.py --checkpoint_path checkpoints/wav2lip_gan.pth --face input_video.mp4 --audio input_audio.wav

echo.
echo Wav2Lip Inference Script
echo ========================
echo.
echo Make sure you have:
echo   1. A checkpoint file (.pth) in the checkpoints folder
echo   2. A video file with a face (.mp4, .avi, etc.)
echo   3. An audio file (.wav, .mp3, etc.)
echo.
echo Example command:
echo   python inference.py --checkpoint_path checkpoints/wav2lip_gan.pth --face my_video.mp4 --audio my_audio.wav
echo.
echo Press any key to continue or Ctrl+C to cancel...
pause >nul

REM Uncomment and modify the line below to run inference:
REM python inference.py --checkpoint_path checkpoints/wav2lip_gan.pth --face input_video.mp4 --audio input_audio.wav

