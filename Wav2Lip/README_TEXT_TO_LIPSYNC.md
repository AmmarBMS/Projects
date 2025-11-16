# Text-to-LipSync Pipeline

This script combines **Text-to-Speech (TTS)** with **Wav2Lip** to create lip-synced videos directly from text!

## How It Works

1. **Text → Audio**: Converts your text to speech using a TTS library
2. **Video + Audio → Lip-Sync**: Uses Wav2Lip to sync the lips in your video to the generated audio

## Installation

Install one of these TTS libraries:

### Option 1: pyttsx3 (Offline, No Internet Required)
```powershell
pip install pyttsx3
```

### Option 2: gTTS (Google Text-to-Speech - Requires Internet)
```powershell
pip install gtts
```

### Option 3: edge-tts (Microsoft Edge TTS - Requires Internet, Best Quality)
```powershell
pip install edge-tts
```

## Usage

### Basic Usage
```powershell
cd Wav2Lip
python text_to_lipsync.py --text "Hello, this is a test" --face "my_video.mp4"
```

### Full Example
```powershell
python text_to_lipsync.py `
  --text "Hello world! This is a lip-synced video generated from text." `
  --face "input_video.mp4" `
  --checkpoint_path "checkpoints/checkpoints/Wav2Lip-SD-GAN.pt" `
  --outfile "results/my_output.mp4"
```

### Auto-Install TTS Library
```powershell
python text_to_lipsync.py --text "Hello" --face "video.mp4" --install_tts
```

## Arguments

- `--text` (required): The text you want to convert to speech
- `--face` (required): Video or image file with a face
- `--checkpoint_path`: Path to Wav2Lip checkpoint (default: checkpoints/checkpoints/Wav2Lip-SD-GAN.pt)
- `--tts_library`: Choose TTS library: pyttsx3, gtts, or edge_tts (auto-detects if not specified)
- `--outfile`: Output video file (default: results/text_to_lipsync_output.mp4)
- `--voice`: Voice to use (for edge_tts or gtts)
- `--install_tts`: Automatically install pyttsx3 if no TTS library is found

## Examples

### Simple Example
```powershell
python text_to_lipsync.py --text "Welcome to Wav2Lip!" --face "person.jpg"
```

### With Custom Voice (edge-tts)
```powershell
python text_to_lipsync.py --text "Hello" --face "video.mp4" --tts_library edge_tts --voice "en-US-GuyNeural"
```

### With Google TTS
```powershell
python text_to_lipsync.py --text "Bonjour" --face "video.mp4" --tts_library gtts --voice "fr"
```

## TTS Library Comparison

| Library | Internet Required | Quality | Speed | Languages |
|---------|------------------|---------|-------|-----------|
| pyttsx3 | No | Good | Fast | Limited |
| gTTS | Yes | Better | Medium | Many |
| edge-tts | Yes | Best | Medium | Many |

## Notes

- The script automatically detects which TTS library is available
- If no TTS library is found, use `--install_tts` to auto-install pyttsx3
- For best quality, use `edge-tts` (requires internet)
- For offline use, use `pyttsx3`

## Troubleshooting

- **No TTS library found**: Install one using `pip install pyttsx3` or use `--install_tts`
- **Audio quality issues**: Try using `edge-tts` for better quality
- **Face not detected**: Make sure your video/image has a clear face visible

