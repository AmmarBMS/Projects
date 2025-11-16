# Running Wav2Lip Inference

## Quick Start

### Option 1: Using PowerShell Script (Recommended for Windows)

```powershell
.\run_inference.ps1 -Checkpoint "checkpoints/wav2lip_gan.pth" -Face "my_video.mp4" -Audio "my_audio.wav"
```

### Option 2: Direct Python Command

**Important:** In PowerShell, you must use quotes around file paths:

```powershell
python inference.py --checkpoint_path "checkpoints/wav2lip_gan.pth" --face "my_video.mp4" --audio "my_audio.wav"
```

**NOT this (will cause errors):**
```powershell
python inference.py --checkpoint_path <checkpoint> --face <video.mp4> --audio <audio.wav>
```

## Getting Checkpoint Files

Download the pre-trained models from:
- **Wav2Lip (highly accurate)**: https://drive.google.com/drive/folders/153HLrqlBNxzZcHi17PEvP09kkAfzRshM?usp=share_link
- **Wav2Lip + GAN (better visual quality)**: https://drive.google.com/file/d/15G3U08c8xsCkOqQxE38Z2XXDnPcOptNk/view?usp=share_link

Save the downloaded `.pth` files to the `checkpoints/` folder.

## Command Line Options

```
--checkpoint_path    Path to the checkpoint file (.pth)
--face               Path to video/image with face
--audio              Path to audio file (.wav, .mp3, or video with audio)
--outfile            Output video path (default: results/result_voice.mp4)
--pads               Padding: top bottom left right (default: 0 10 0 0)
--resize_factor      Reduce resolution by this factor (default: 1)
--nosmooth           Disable face detection smoothing
```

## Examples

### Basic usage:
```powershell
python inference.py --checkpoint_path "checkpoints/wav2lip_gan.pth" --face "video.mp4" --audio "audio.wav"
```

### With custom output and padding:
```powershell
python inference.py --checkpoint_path "checkpoints/wav2lip_gan.pth" --face "video.mp4" --audio "audio.wav" --outfile "output.mp4" --pads 0 20 0 0
```

### Lower resolution for better results:
```powershell
python inference.py --checkpoint_path "checkpoints/wav2lip_gan.pth" --face "video.mp4" --audio "audio.wav" --resize_factor 2
```

## Troubleshooting

- **Face not detected**: Try adjusting `--pads` (e.g., `--pads 0 20 0 0` to include chin)
- **Poor quality**: Try `--resize_factor 2` for lower resolution input
- **Two mouths artifact**: Use `--nosmooth` flag
- **Checkpoint not found**: Make sure you've downloaded and placed the `.pth` file in the `checkpoints/` folder

