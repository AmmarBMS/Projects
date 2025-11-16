"""
Text-to-LipSync Pipeline
Combines Text-to-Speech (TTS) with Wav2Lip to create lip-synced videos from text
"""
import os
import sys

# Set environment variables BEFORE importing torch to prefer NVIDIA GPU over Intel
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # Avoid OpenMP conflicts with Intel libraries
# Uncomment the line below if you have multiple GPUs and want to specify which one
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use first NVIDIA GPU

import argparse
import subprocess
import platform

def check_tts_available():
    """Check if TTS libraries are available"""
    try:
        import pyttsx3
        return 'pyttsx3'
    except ImportError:
        pass
    
    try:
        import gtts
        return 'gtts'
    except ImportError:
        pass
    
    try:
        import edge_tts
        return 'edge_tts'
    except ImportError:
        pass
    
    return None

def install_tts_library(library='pyttsx3'):
    """Install a TTS library"""
    print(f"Installing {library}...")
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', library])
    print(f"{library} installed successfully!")

def text_to_speech_pyttsx3(text, output_file='temp/tts_output.wav'):
    """Convert text to speech using pyttsx3"""
    import pyttsx3
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    engine = pyttsx3.init()
    
    # Set properties (optional)
    engine.setProperty('rate', 150)  # Speed of speech
    engine.setProperty('volume', 0.9)  # Volume level
    
    # Save to file
    engine.save_to_file(text, output_file)
    engine.runAndWait()
    
    print(f"Audio saved to: {output_file}")
    return output_file

def text_to_speech_gtts(text, output_file='temp/tts_output.wav', lang='en'):
    """Convert text to speech using gTTS (Google Text-to-Speech)"""
    from gtts import gTTS
    import tempfile
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Generate speech
    tts = gTTS(text=text, lang=lang, slow=False)
    
    # Save to temporary mp3 file first
    temp_mp3 = output_file.replace('.wav', '.mp3')
    tts.save(temp_mp3)
    
    # Convert mp3 to wav using ffmpeg
    if platform.system() == 'Windows':
        cmd = f'ffmpeg -y -i "{temp_mp3}" "{output_file}"'
    else:
        cmd = f'ffmpeg -y -i {temp_mp3} {output_file}'
    
    subprocess.call(cmd, shell=True)
    
    # Clean up temp file
    if os.path.exists(temp_mp3):
        os.remove(temp_mp3)
    
    print(f"Audio saved to: {output_file}")
    return output_file

def text_to_speech_edge_tts(text, output_file='temp/tts_output.wav', voice='en-US-AriaNeural'):
    """Convert text to speech using edge-tts (Microsoft Edge TTS)"""
    import edge_tts
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Generate speech
    communicate = edge_tts.Communicate(text, voice)
    communicate.save(output_file)
    
    print(f"Audio saved to: {output_file}")
    return output_file

def get_available_voices_edgetts():
    """Get list of available voices for edge-tts"""
    try:
        import edge_tts
        import asyncio
        
        async def _get_voices():
            voices = await edge_tts.list_voices()
            return voices
        
        voices = asyncio.run(_get_voices())
        # Filter English voices and return as list
        english_voices = [v for v in voices if v['Locale'].startswith('en')]
        return english_voices
    except:
        return []

def get_saved_avatars():
    """Get list of saved avatars from config file"""
    config_file = 'avatars_config.txt'
    avatars = []
    
    # Default avatars
    default_avatars = [
        {
            'name': 'Man (Video)',
            'path': r'C:\Users\chris\Downloads\WhatsApp Video 2025-11-16 at 23.56.52_24713fae.mp4',
            'type': 'video'
        },
        {
            'name': 'Woman (Image)',
            'path': r'C:\Users\chris\Downloads\WhatsApp Image 2025-11-17 at 00.04.38_cb05554d.jpg',
            'type': 'image'
        }
    ]
    
    # Check if config file exists
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        parts = line.split('|')
                        if len(parts) >= 2:
                            avatars.append({
                                'name': parts[0].strip(),
                                'path': parts[1].strip(),
                                'type': parts[2].strip() if len(parts) > 2 else 'video'
                            })
        except:
            pass
    
    # If no avatars in config, use defaults
    if not avatars:
        avatars = default_avatars
        # Save defaults to config
        save_avatars_to_config(avatars)
    
    # Filter out avatars that don't exist
    valid_avatars = []
    for avatar in avatars:
        if os.path.exists(avatar['path']):
            valid_avatars.append(avatar)
        else:
            print(f"Warning: Avatar '{avatar['name']}' not found at {avatar['path']}")
    
    return valid_avatars if valid_avatars else default_avatars

def save_avatars_to_config(avatars):
    """Save avatars list to config file"""
    config_file = 'avatars_config.txt'
    try:
        with open(config_file, 'w', encoding='utf-8') as f:
            f.write("# Avatar Configuration\n")
            f.write("# Format: Name|Path|Type\n")
            f.write("# Type can be 'video' or 'image'\n\n")
            for avatar in avatars:
                f.write(f"{avatar['name']}|{avatar['path']}|{avatar['type']}\n")
    except Exception as e:
        print(f"Warning: Could not save avatar config: {e}")

def list_available_videos(directory='.'):
    """List available video files in directory"""
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv']
    videos = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if any(file.lower().endswith(ext) for ext in video_extensions):
                full_path = os.path.join(root, file)
                if 'temp' not in full_path and 'results' not in full_path:
                    videos.append(full_path)
    return videos

def interactive_input():
    """Get interactive user input"""
    print("=" * 60)
    print("Text-to-LipSync - Interactive Mode")
    print("=" * 60)
    print()
    
    # Get text input
    print("Step 1: Enter your text message")
    print("-" * 60)
    text = input("Text to convert to speech: ").strip()
    if not text:
        print("Error: Text cannot be empty!")
        return None
    print()
    
    # Get video/avatar selection
    print("Step 2: Select avatar/person")
    print("-" * 60)
    
    # Get saved avatars
    avatars = get_saved_avatars()
    
    print("Options:")
    print("  1. Choose from saved avatars")
    print("  2. Enter path to video/image file")
    print("  3. Browse for video/image file")
    print("  4. List available videos in current directory")
    
    choice = input("\nEnter choice (1/2/3/4): ").strip()
    
    face_path = None
    if choice == '1':
        if avatars:
            print("\nSaved Avatars:")
            for i, avatar in enumerate(avatars, 1):
                file_type = "📹 Video" if avatar['type'] == 'video' else "🖼️ Image"
                print(f"  {i}. {avatar['name']} ({file_type})")
            avatar_choice = input("\nEnter number to select avatar: ").strip()
            try:
                idx = int(avatar_choice) - 1
                if 0 <= idx < len(avatars):
                    face_path = avatars[idx]['path']
                    print(f"Selected: {avatars[idx]['name']}")
                else:
                    print("Invalid selection. Please enter path manually:")
                    face_path = input("Path: ").strip().strip('"')
            except:
                print("Invalid selection. Please enter path manually:")
                face_path = input("Path: ").strip().strip('"')
        else:
            print("No saved avatars found. Please enter path manually:")
            face_path = input("Path: ").strip().strip('"')
    elif choice == '2':
        face_path = input("Enter full path to video/image file: ").strip().strip('"')
    elif choice == '3':
        print("\nPlease paste the full path to your video/image file:")
        face_path = input("Path: ").strip().strip('"')
    elif choice == '4':
        videos = list_available_videos('.')
        if videos:
            print("\nAvailable videos:")
            for i, vid in enumerate(videos[:10], 1):
                print(f"  {i}. {vid}")
            if len(videos) > 10:
                print(f"  ... and {len(videos) - 10} more")
            vid_choice = input("\nEnter number or path: ").strip()
            try:
                idx = int(vid_choice) - 1
                if 0 <= idx < len(videos):
                    face_path = videos[idx]
                else:
                    face_path = vid_choice
            except:
                face_path = vid_choice
        else:
            print("No videos found. Please enter path manually:")
            face_path = input("Path: ").strip().strip('"')
    else:
        face_path = choice  # Assume they entered a path directly
    
    if not face_path or not os.path.isfile(face_path):
        print(f"Error: Video/image file not found: {face_path}")
        return None
    print()
    
    # Get voice selection
    print("Step 3: Select voice (optional)")
    print("-" * 60)
    tts_lib = check_tts_available()
    if not tts_lib:
        print("No TTS library found. Installing pyttsx3...")
        install_tts_library('pyttsx3')
        tts_lib = 'pyttsx3'
    
    voice = None
    if tts_lib == 'edge_tts':
        voices = get_available_voices_edgetts()
        if voices:
            print("\nAvailable voices (showing first 10):")
            for i, v in enumerate(voices[:10], 1):
                print(f"  {i}. {v['ShortName']} - {v['Gender']} ({v['Locale']})")
            voice_choice = input("\nEnter number or voice name (press Enter for default): ").strip()
            if voice_choice:
                try:
                    idx = int(voice_choice) - 1
                    if 0 <= idx < len(voices):
                        voice = voices[idx]['ShortName']
                    else:
                        voice = voice_choice
                except:
                    voice = voice_choice
        else:
            voice = input("Enter voice name (e.g., en-US-AriaNeural) or press Enter for default: ").strip() or None
    elif tts_lib == 'gtts':
        print("Available languages:")
        print("  en - English")
        print("  es - Spanish")
        print("  fr - French")
        print("  de - German")
        print("  it - Italian")
        print("  pt - Portuguese")
        print("  ... and more")
        voice = input("Enter language code (e.g., 'en', 'fr') or press Enter for English: ").strip() or 'en'
    else:
        print("Using pyttsx3 (offline TTS - limited voice options)")
        voice = None
    print()
    
    # Get output filename
    print("Step 4: Output file (optional)")
    print("-" * 60)
    outfile = input("Output filename (press Enter for default): ").strip()
    if not outfile:
        outfile = 'results/text_to_lipsync_output.mp4'
    elif not outfile.endswith('.mp4'):
        outfile += '.mp4'
    if not os.path.isabs(outfile) and not outfile.startswith('results/'):
        outfile = os.path.join('results', outfile)
    print()
    
    return {
        'text': text,
        'face': face_path,
        'voice': voice,
        'outfile': outfile,
        'tts_library': tts_lib
    }

def main():
    parser = argparse.ArgumentParser(description='Text-to-LipSync: Create lip-synced videos from text')
    parser.add_argument('--text', type=str, default=None, help='Text to convert to speech (interactive if not provided)')
    parser.add_argument('--face', type=str, default=None, help='Video/image file with a face (interactive if not provided)')
    parser.add_argument('--checkpoint_path', type=str, 
                       default='checkpoints/checkpoints/Wav2Lip-SD-GAN.pt',
                       help='Path to Wav2Lip checkpoint')
    parser.add_argument('--tts_library', type=str, choices=['pyttsx3', 'gtts', 'edge_tts'],
                       default=None, help='TTS library to use (auto-detect if not specified)')
    parser.add_argument('--outfile', type=str, default=None,
                       help='Output video file (interactive if not provided)')
    parser.add_argument('--voice', type=str, default=None,
                       help='Voice to use (for edge_tts or gtts)')
    parser.add_argument('--install_tts', action='store_true',
                       help='Automatically install TTS library if not available')
    parser.add_argument('--interactive', action='store_true', default=False,
                       help='Force interactive mode (prompts for all inputs)')
    
    args = parser.parse_args()
    
    # If interactive mode or missing required args, get interactive input
    if args.interactive or not args.text or not args.face:
        interactive_data = interactive_input()
        if not interactive_data:
            return 1
        
        # Override args with interactive input
        args.text = args.text or interactive_data['text']
        args.face = args.face or interactive_data['face']
        args.voice = args.voice or interactive_data.get('voice')
        args.outfile = args.outfile or interactive_data.get('outfile')
        if not args.tts_library:
            args.tts_library = interactive_data.get('tts_library')
    
    print("=" * 60)
    print("Text-to-LipSync Pipeline")
    print("=" * 60)
    print()
    
    # Validate inputs
    if not args.text:
        print("Error: Text is required!")
        return 1
    
    if not args.face:
        print("Error: Face video/image is required!")
        return 1
    
    # Check if face file exists
    if not os.path.isfile(args.face):
        print(f"Error: Face video/image not found: {args.face}")
        return 1
    
    # Check if checkpoint exists (will be checked again with full path later)
    # This is just a preliminary check - actual path resolution happens later
    
    # Set default outfile if not provided
    if not args.outfile:
        args.outfile = 'results/text_to_lipsync_output.mp4'
    
    # Step 1: Text-to-Speech
    print("Step 1: Converting text to speech...")
    print(f"Text: {args.text}")
    print()
    
    # Determine which TTS library to use
    tts_lib = args.tts_library
    if not tts_lib:
        tts_lib = check_tts_available()
        if not tts_lib:
            print("No TTS library found!")
            if args.install_tts:
                print("Installing pyttsx3 (offline TTS)...")
                install_tts_library('pyttsx3')
                tts_lib = 'pyttsx3'
            else:
                print("\nPlease install a TTS library:")
                print("  pip install pyttsx3          # Offline, works without internet")
                print("  pip install gtts             # Requires internet, better quality")
                print("  pip install edge-tts         # Requires internet, best quality")
                print("\nOr use --install_tts flag to auto-install pyttsx3")
                return 1
    
    print(f"Using TTS library: {tts_lib}")
    
    # Generate audio
    audio_file = 'temp/tts_output.wav'
    try:
        if tts_lib == 'pyttsx3':
            text_to_speech_pyttsx3(args.text, audio_file)
        elif tts_lib == 'gtts':
            lang = args.voice if args.voice else 'en'
            text_to_speech_gtts(args.text, audio_file, lang=lang)
        elif tts_lib == 'edge_tts':
            voice = args.voice if args.voice else 'en-US-AriaNeural'
            text_to_speech_edge_tts(args.text, audio_file, voice=voice)
    except Exception as e:
        print(f"Error generating speech: {e}")
        return 1
    
    print()
    
    # Step 2: Lip-sync with Wav2Lip
    print("Step 2: Running Wav2Lip to sync lips...")
    print()
    
    # Import and run inference
    try:
        # Get absolute paths
        wav2lip_dir = os.path.dirname(os.path.abspath(__file__))
        
        # Handle relative paths - make them relative to Wav2Lip directory
        if not os.path.isabs(args.checkpoint_path):
            checkpoint_path = os.path.join(wav2lip_dir, args.checkpoint_path)
        else:
            checkpoint_path = args.checkpoint_path
        
        # Normalize path to fix any double slashes or path issues
        checkpoint_path = os.path.normpath(checkpoint_path)
        
        # Verify checkpoint exists
        if not os.path.isfile(checkpoint_path):
            print(f"Error: Checkpoint not found: {checkpoint_path}")
            print(f"Please ensure the checkpoint file exists.")
            return 1
            
        if not os.path.isabs(args.face):
            face_path = os.path.join(wav2lip_dir, args.face)
        else:
            face_path = args.face
            
        if not os.path.isabs(audio_file):
            audio_path = os.path.join(wav2lip_dir, audio_file)
        else:
            audio_path = audio_file
            
        if not os.path.isabs(args.outfile):
            outfile_path = os.path.join(wav2lip_dir, args.outfile)
        else:
            outfile_path = args.outfile
        
        # Create results directory if needed
        outfile_dir = os.path.dirname(outfile_path)
        if outfile_dir:
            os.makedirs(outfile_dir, exist_ok=True)
        
        # Ensure temp directory exists
        temp_dir = os.path.join(wav2lip_dir, 'temp')
        os.makedirs(temp_dir, exist_ok=True)
        
        # Change to Wav2Lip directory
        original_dir = os.getcwd()
        os.chdir(wav2lip_dir)
        
        # Run inference
        cmd = [
            sys.executable, 'inference.py',
            '--checkpoint_path', checkpoint_path,
            '--face', face_path,
            '--audio', audio_path,
            '--outfile', outfile_path
        ]
        
        print(f"Running: {' '.join(cmd)}")
        print()
        
        # Set environment variables for subprocess (fix OpenMP conflicts)
        env = os.environ.copy()
        env['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
        
        result = subprocess.run(cmd, cwd=wav2lip_dir, env=env)
        
        os.chdir(original_dir)
        
        if result.returncode == 0:
            print()
            print("=" * 60)
            print("Success! Lip-synced video created!")
            print(f"Output: {args.outfile}")
            print("=" * 60)
            return 0
        else:
            print("Error: Wav2Lip inference failed")
            return 1
            
    except Exception as e:
        print(f"Error running Wav2Lip: {e}")
        return 1

if __name__ == '__main__':
    sys.exit(main())

