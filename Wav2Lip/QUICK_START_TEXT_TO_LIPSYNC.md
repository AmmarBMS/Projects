# Quick Start: Text-to-LipSync

## ✅ What You Have
- ✅ Trained Wav2Lip models (ready to use)
- ✅ gTTS library installed (for text-to-speech)
- ✅ Text-to-LipSync script ready

## 🚀 How to Use

### Step 1: Get a Video/Image with a Face
You need a video file (`.mp4`, `.avi`) or image (`.jpg`, `.png`) with a face in it.

### Step 2: Run the Script

**Basic Command:**
```powershell
cd Wav2Lip
python text_to_lipsync.py --text "Hello, this is a test" --face "your_video.mp4"
```

**Full Example:**
```powershell
python text_to_lipsync.py `
  --text "Welcome to Wav2Lip! This video was created from text." `
  --face "person_video.mp4" `
  --checkpoint_path "checkpoints/checkpoints/Wav2Lip-SD-GAN.pt" `
  --outfile "results/my_output.mp4"
```

**Using PowerShell Helper Script:**
```powershell
.\run_text_to_lipsync.ps1 -Text "Hello world!" -Face "video.mp4"
```

## 📋 What the Script Does

1. **Converts Text → Audio**
   - Takes your text
   - Uses gTTS to generate speech audio
   - Saves to `temp/tts_output.wav`

2. **Syncs Lips to Audio**
   - Takes your video/image with face
   - Uses Wav2Lip to sync lip movements
   - Matches lips to the generated audio

3. **Saves Result**
   - Outputs final video to `results/text_to_lipsync_output.mp4` (or your custom path)

## 🎯 Example Workflow

```powershell
# 1. Make sure you're in the Wav2Lip directory
cd Wav2Lip

# 2. Run with your text and video
python text_to_lipsync.py --text "This is amazing!" --face "my_face_video.mp4"

# 3. Find your result in results/text_to_lipsync_output.mp4
```

## ⚙️ Options

- `--text`: Your text message (required)
- `--face`: Video/image with face (required)
- `--checkpoint_path`: Model to use (default: checkpoints/checkpoints/Wav2Lip-SD-GAN.pt)
- `--outfile`: Output file path (default: results/text_to_lipsync_output.mp4)
- `--tts_library`: Choose TTS (gtts, pyttsx3, edge_tts) - auto-detects if not specified
- `--voice`: Voice/language for TTS (e.g., "en", "fr", "es")

## 🎬 Ready to Test?

Once you have a video file with a face, you can run:

```powershell
python text_to_lipsync.py --text "Hello, this works!" --face "your_video.mp4"
```

The script will automatically:
1. ✅ Convert your text to audio
2. ✅ Sync the lips in your video
3. ✅ Save the result

**That's it!** 🎉

