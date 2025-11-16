"""Quick script to check if all required files are present for inference"""
import os
from pathlib import Path

print("=" * 60)
print("Wav2Lip Inference - File Check")
print("=" * 60)
print()

# Check for checkpoint files
checkpoint_dir = Path("checkpoints")
checkpoints_found = []

if checkpoint_dir.exists():
    # Check in checkpoints/ and checkpoints/checkpoints/
    for pth_file in checkpoint_dir.rglob("*.pth"):
        checkpoints_found.append(str(pth_file))
    for pt_file in checkpoint_dir.rglob("*.pt"):
        checkpoints_found.append(str(pt_file))

if checkpoints_found:
    print("[OK] Checkpoint files found:")
    for ckpt in checkpoints_found:
        print(f"  - {ckpt}")
else:
    print("[X] No checkpoint files found in checkpoints/ directory")
print()

# Check for video files
video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv']
video_files = []
for ext in video_extensions:
    for video in Path('.').rglob(f'*{ext}'):
        if 'temp' not in str(video) and 'results' not in str(video):
            video_files.append(str(video))

if video_files:
    print("[OK] Video files found:")
    for vid in video_files[:5]:  # Show first 5
        print(f"  - {vid}")
    if len(video_files) > 5:
        print(f"  ... and {len(video_files) - 5} more")
else:
    print("[X] No video files found")
    print("  Please add a video file (.mp4, .avi, etc.) with a face")
print()

# Check for audio files
audio_extensions = ['.wav', '.mp3', '.m4a', '.flac']
audio_files = []
for ext in audio_extensions:
    for audio in Path('.').rglob(f'*{ext}'):
        if 'temp' not in str(audio) and 'results' not in str(audio):
            audio_files.append(str(audio))

if audio_files:
    print("[OK] Audio files found:")
    for aud in audio_files[:5]:  # Show first 5
        print(f"  - {aud}")
    if len(audio_files) > 5:
        print(f"  ... and {len(audio_files) - 5} more")
else:
    print("[X] No audio files found")
    print("  Please add an audio file (.wav, .mp3, etc.)")
print()

print("=" * 60)
if checkpoints_found and video_files and audio_files:
    print("[OK] All files ready! You can run inference now.")
    print()
    print("Example command:")
    print(f'  python inference.py --checkpoint_path "{checkpoints_found[0]}" --face "{video_files[0]}" --audio "{audio_files[0]}"')
else:
    print("[!] Missing files. Please add the missing files above.")
print("=" * 60)

