from os import listdir, path
import os
import sys

# Set environment variables BEFORE importing torch to prefer NVIDIA GPU over Intel
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # Avoid OpenMP conflicts with Intel libraries
# Uncomment the line below if you have multiple GPUs and want to specify which one
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'  # Use first NVIDIA GPU

import numpy as np
import scipy, cv2, argparse, audio
import json, subprocess, random, string
from tqdm import tqdm
from glob import glob
import torch, face_detection
from models import Wav2Lip
import platform

parser = argparse.ArgumentParser(description='Inference code to lip-sync videos in the wild using Wav2Lip models')

parser.add_argument('--checkpoint_path', type=str, 
					help='Name of saved checkpoint to load weights from', required=True)

parser.add_argument('--face', type=str, 
					help='Filepath of video/image that contains faces to use', required=True)
parser.add_argument('--audio', type=str, 
					help='Filepath of video/audio file to use as raw audio source', required=True)
parser.add_argument('--outfile', type=str, help='Video path to save result. See default for an e.g.', 
								default='results/result_voice.mp4')

parser.add_argument('--static', type=bool, 
					help='If True, then use only first video frame for inference', default=False)
parser.add_argument('--fps', type=float, help='Can be specified only if input is a static image (default: 25)', 
					default=25., required=False)

parser.add_argument('--pads', nargs='+', type=int, default=[0, 20, 0, 0], 
					help='Padding (top, bottom, left, right). Increased bottom padding for better chin/mouth coverage')

parser.add_argument('--face_det_batch_size', type=int, 
					help='Batch size for face detection', default=16)
parser.add_argument('--wav2lip_batch_size', type=int, help='Batch size for Wav2Lip model(s)', default=128)

parser.add_argument('--resize_factor', default=1, type=int, 
			help='Reduce the resolution by this factor. Sometimes, best results are obtained at 480p or 720p')

parser.add_argument('--crop', nargs='+', type=int, default=[0, -1, 0, -1], 
					help='Crop video to a smaller region (top, bottom, left, right). Applied after resize_factor and rotate arg. ' 
					'Useful if multiple face present. -1 implies the value will be auto-inferred based on height, width')

parser.add_argument('--box', nargs='+', type=int, default=[-1, -1, -1, -1], 
					help='Specify a constant bounding box for the face. Use only as a last resort if the face is not detected.'
					'Also, might work only if the face is not moving around much. Syntax: (top, bottom, left, right).')

parser.add_argument('--rotate', default=False, action='store_true',
					help='Sometimes videos taken from a phone can be flipped 90deg. If true, will flip video right by 90deg.'
					'Use if you get a flipped result, despite feeding a normal looking video')

parser.add_argument('--nosmooth', default=False, action='store_true',
					help='Prevent smoothing face detections over a short temporal window')

args = parser.parse_args()
args.img_size = 96

if os.path.isfile(args.face) and args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
	args.static = True

def get_smoothened_boxes(boxes, T):
	for i in range(len(boxes)):
		if i + T > len(boxes):
			window = boxes[len(boxes) - T:]
		else:
			window = boxes[i : i + T]
		boxes[i] = np.mean(window, axis=0)
	return boxes

def face_detect(images):
	detector = face_detection.FaceAlignment(face_detection.LandmarksType._2D, 
											flip_input=False, device=device)

	batch_size = args.face_det_batch_size
	
	while 1:
		predictions = []
		try:
			for i in tqdm(range(0, len(images), batch_size)):
				predictions.extend(detector.get_detections_for_batch(np.array(images[i:i + batch_size])))
		except RuntimeError:
			if batch_size == 1: 
				raise RuntimeError('Image too big to run face detection on GPU. Please use the --resize_factor argument')
			batch_size //= 2
			print('Recovering from OOM error; New batch size: {}'.format(batch_size))
			continue
		break

	results = []
	pady1, pady2, padx1, padx2 = args.pads
	for rect, image in zip(predictions, images):
		if rect is None:
			cv2.imwrite('temp/faulty_frame.jpg', image) # check this frame where the face was not detected.
			raise ValueError('Face not detected! Ensure the video contains a face in all the frames.')

		# Improved padding: ensure chin and full mouth area is included
		# Increase bottom padding to include chin, and side padding for better mouth coverage
		y1 = max(0, rect[1] - pady1)
		y2 = min(image.shape[0], rect[3] + pady2)
		x1 = max(0, rect[0] - padx1)
		x2 = min(image.shape[1], rect[2] + padx2)
		
		# Ensure minimum face region size for better quality
		face_width = x2 - x1
		face_height = y2 - y1
		min_size = 96  # Match img_size
		
		if face_width < min_size or face_height < min_size:
			# Expand bounding box to minimum size
			center_x = (x1 + x2) // 2
			center_y = (y1 + y2) // 2
			x1 = max(0, center_x - min_size // 2)
			x2 = min(image.shape[1], center_x + min_size // 2)
			y1 = max(0, center_y - min_size // 2)
			y2 = min(image.shape[0], center_y + min_size // 2)
		
		results.append([x1, y1, x2, y2])

	boxes = np.array(results)
	if not args.nosmooth: boxes = get_smoothened_boxes(boxes, T=5)
	results = [[image[y1: y2, x1:x2], (y1, y2, x1, x2)] for image, (x1, y1, x2, y2) in zip(images, boxes)]

	del detector
	return results 

def datagen(frames, mels):
	img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

	if args.box[0] == -1:
		if not args.static:
			face_det_results = face_detect(frames) # BGR2RGB for CNN face detection
		else:
			face_det_results = face_detect([frames[0]])
	else:
		print('Using the specified bounding box instead of face detection...')
		y1, y2, x1, x2 = args.box
		face_det_results = [[f[y1: y2, x1:x2], (y1, y2, x1, x2)] for f in frames]

	for i, m in enumerate(mels):
		idx = 0 if args.static else i%len(frames)
		frame_to_save = frames[idx].copy()
		face, coords = face_det_results[idx].copy()

		face = cv2.resize(face, (args.img_size, args.img_size))
			
		img_batch.append(face)
		mel_batch.append(m)
		frame_batch.append(frame_to_save)
		coords_batch.append(coords)

		if len(img_batch) >= args.wav2lip_batch_size:
			img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

			img_masked = img_batch.copy()
			img_masked[:, args.img_size//2:] = 0

			img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
			mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

			yield img_batch, mel_batch, frame_batch, coords_batch
			img_batch, mel_batch, frame_batch, coords_batch = [], [], [], []

	if len(img_batch) > 0:
		img_batch, mel_batch = np.asarray(img_batch), np.asarray(mel_batch)

		img_masked = img_batch.copy()
		img_masked[:, args.img_size//2:] = 0

		img_batch = np.concatenate((img_masked, img_batch), axis=3) / 255.
		mel_batch = np.reshape(mel_batch, [len(mel_batch), mel_batch.shape[1], mel_batch.shape[2], 1])

		yield img_batch, mel_batch, frame_batch, coords_batch

mel_step_size = 16

# Explicitly select NVIDIA GPU (avoid Intel integrated graphics)
def get_nvidia_device():
	"""Get NVIDIA CUDA device, explicitly avoiding Intel GPUs"""
	try:
		if not torch.cuda.is_available():
			print('CUDA not available. Falling back to CPU.')
			return 'cpu'
		
		# List all CUDA devices
		cuda_device_count = torch.cuda.device_count()
		if cuda_device_count == 0:
			print('No CUDA devices found. Falling back to CPU.')
			return 'cpu'
		
		print(f'\n=== GPU Detection ===')
		print(f'Found {cuda_device_count} CUDA device(s):')
		
		# Check each device and prefer RTX 4070 or other high-end NVIDIA GPUs
		nvidia_device = None
		device_names = []
		rtx_4070_device = None
		
		for i in range(cuda_device_count):
			try:
				device_name = torch.cuda.get_device_name(i)
				device_props = torch.cuda.get_device_properties(i)
				device_names.append(device_name)
				memory_gb = device_props.total_memory / (1024**3)
				print(f'  Device {i}: {device_name}')
				print(f'    Compute Capability: {device_props.major}.{device_props.minor}')
				print(f'    Total Memory: {memory_gb:.1f} GB')
				
				# Prefer RTX 4070 specifically
				device_lower = device_name.lower()
				if 'rtx 4070' in device_lower:
					rtx_4070_device = i
					print(f'    -> ⭐ RTX 4070 found!')
				
				# Prefer NVIDIA devices (avoid Intel)
				if any(keyword in device_lower for keyword in ['nvidia', 'geforce', 'quadro', 'tesla', 'rtx', 'gtx']):
					if 'intel' not in device_lower:  # Explicitly exclude Intel
						if nvidia_device is None:  # Use first NVIDIA found as fallback
							nvidia_device = i
			except Exception as e:
				print(f'  Device {i}: Error getting device info: {e}')
				continue
		
		# Prioritize RTX 4070 if found, otherwise use first NVIDIA
		if rtx_4070_device is not None:
			nvidia_device = rtx_4070_device
			print(f'\n  -> ✓ Selected RTX 4070 (device {rtx_4070_device})')
		elif nvidia_device is not None:
			print(f'\n  -> ✓ Selected NVIDIA GPU (device {nvidia_device}): {device_names[nvidia_device]}')
		elif cuda_device_count > 0:
			# Fallback to device 1 if available, otherwise device 0
			if cuda_device_count > 1:
				nvidia_device = 1
				print(f'\n  -> Using device 1: {device_names[1] if len(device_names) > 1 else "Unknown"}')
			else:
				nvidia_device = 0
				first_device = device_names[0] if device_names else 'Unknown'
				if 'intel' in first_device.lower():
					print(f'\n  -> ⚠ Warning: First device appears to be Intel: {first_device}')
					print(f'  -> Attempting to use anyway (may be slower)')
				else:
					print(f'\n  -> Using first CUDA device: {first_device}')
		
		if nvidia_device is not None:
			device_str = f'cuda:{nvidia_device}'
			# Set as current device
			torch.cuda.set_device(nvidia_device)
			selected_name = device_names[nvidia_device] if nvidia_device < len(device_names) else 'Unknown'
			print(f'\n✓ Using GPU (device {nvidia_device}): {selected_name}')
			print('=' * 50)
			return device_str
		else:
			print('No suitable GPU found. Falling back to CPU.')
			return 'cpu'
	except Exception as e:
		print(f'Error during GPU detection: {e}')
		print('Falling back to CPU.')
		return 'cpu'

device = get_nvidia_device()

def _load(checkpoint_path):
	# Check if device is CUDA (handles both 'cuda' and 'cuda:0' formats)
	if 'cuda' in device:
		# Explicitly set weights_only=False to suppress FutureWarning for trusted checkpoint files
		checkpoint = torch.load(checkpoint_path, weights_only=False)
	else:
		checkpoint = torch.load(checkpoint_path,
								map_location=lambda storage, loc: storage,
								weights_only=False)
	return checkpoint

def load_model(path):
	model = Wav2Lip()
	print("Loading checkpoint from: {}".format(path))
	print("  (This may take 30-60 seconds...)")
	checkpoint = _load(path)
	print("  Checkpoint loaded, processing model...")
	
	# Check if it's a TorchScript model or regular checkpoint
	if isinstance(checkpoint, torch.jit.ScriptModule):
		# It's a TorchScript model - use it directly
		print("  Detected TorchScript model format")
		model = checkpoint.to(device)
		print("  Model moved to device: {}".format(device))
		return model.eval()
	elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
		# Regular checkpoint with state_dict
		print("  Detected state_dict format")
		s = checkpoint["state_dict"]
		new_s = {}
		for k, v in s.items():
			new_s[k.replace('module.', '')] = v
		model.load_state_dict(new_s)
		model = model.to(device)
		print("  Model moved to device: {}".format(device))
		return model.eval()
	else:
		# Try loading as state_dict directly
		try:
			print("  Attempting to load as direct state_dict...")
			new_s = {}
			for k, v in checkpoint.items():
				new_s[k.replace('module.', '')] = v
			model.load_state_dict(new_s)
			model = model.to(device)
			print("  Model moved to device: {}".format(device))
			return model.eval()
		except Exception as e:
			raise ValueError(f"Unknown checkpoint format. Error: {e}")

	model = model.to(device)
	return model.eval()

def main():
	if not os.path.isfile(args.face):
		raise ValueError('--face argument must be a valid path to video/image file')

	elif args.face.split('.')[1] in ['jpg', 'png', 'jpeg']:
		full_frames = [cv2.imread(args.face)]
		fps = args.fps

	else:
		video_stream = cv2.VideoCapture(args.face)
		fps = video_stream.get(cv2.CAP_PROP_FPS)

		print('Reading video frames...')

		full_frames = []
		while 1:
			still_reading, frame = video_stream.read()
			if not still_reading:
				video_stream.release()
				break
			if args.resize_factor > 1:
				frame = cv2.resize(frame, (frame.shape[1]//args.resize_factor, frame.shape[0]//args.resize_factor))

			if args.rotate:
				frame = cv2.rotate(frame, cv2.cv2.ROTATE_90_CLOCKWISE)

			y1, y2, x1, x2 = args.crop
			if x2 == -1: x2 = frame.shape[1]
			if y2 == -1: y2 = frame.shape[0]

			frame = frame[y1:y2, x1:x2]

			full_frames.append(frame)

	print ("Number of frames available for inference: "+str(len(full_frames)))

	if not args.audio.endswith('.wav'):
		print('Extracting raw audio with high quality settings...')
		# Use high-quality audio extraction: mono, 16kHz, 16-bit PCM
		command = 'ffmpeg -y -i {} -ar 16000 -ac 1 -sample_fmt s16 -af "highpass=f=80,lowpass=f=7600,volume=0.98" {}'.format(args.audio, 'temp/temp.wav')
		subprocess.call(command, shell=True)
		args.audio = 'temp/temp.wav'
	else:
		# Re-encode existing WAV to ensure correct format
		print('Normalizing audio format...')
		command = 'ffmpeg -y -i {} -ar 16000 -ac 1 -sample_fmt s16 -af "highpass=f=80,lowpass=f=7600,volume=0.98" {}'.format(args.audio, 'temp/temp_normalized.wav')
		subprocess.call(command, shell=True)
		args.audio = 'temp/temp_normalized.wav'

	print('Loading and processing audio...')
	wav = audio.load_wav(args.audio, 16000)
	
	# Add small epsilon noise for TTS voices to prevent NaN issues
	# This helps with synthetic voices that may have perfect silence
	epsilon = 1e-6
	wav = wav + np.random.normal(0, epsilon, len(wav))
	
	# Normalize audio to prevent clipping while maintaining dynamics
	wav_max = np.abs(wav).max()
	if wav_max > 0:
		wav = wav / (wav_max * 1.1)  # Leave 10% headroom
	
	mel = audio.melspectrogram(wav)
	print(f'Mel spectrogram shape: {mel.shape}')

	if np.isnan(mel.reshape(-1)).sum() > 0:
		print('Warning: NaN detected in mel spectrogram. Adding more noise...')
		wav = wav + np.random.normal(0, 1e-5, len(wav))
		mel = audio.melspectrogram(wav)
		if np.isnan(mel.reshape(-1)).sum() > 0:
			raise ValueError('Mel contains nan after noise addition. Audio file may be corrupted.')

	# Improved mel chunking with better frame alignment
	mel_chunks = []
	mel_idx_multiplier = 80./fps  # 80 mel frames per second at 16kHz
	i = 0
	while 1:
		start_idx = int(i * mel_idx_multiplier)
		if start_idx + mel_step_size > len(mel[0]):
			# Last chunk - use the last mel_step_size frames
			mel_chunks.append(mel[:, len(mel[0]) - mel_step_size:])
			break
		mel_chunks.append(mel[:, start_idx : start_idx + mel_step_size])
		i += 1

	print("Length of mel chunks: {}".format(len(mel_chunks)))
	print(f"Video frames: {len(full_frames)}, Mel chunks: {len(mel_chunks)}")
	
	# Better frame/audio alignment
	original_frame_count = len(full_frames)
	if len(full_frames) > len(mel_chunks):
		# Trim excess frames to match audio exactly
		full_frames = full_frames[:len(mel_chunks)]
		print(f"Trimmed {original_frame_count - len(mel_chunks)} excess frames to match audio")
	elif len(full_frames) < len(mel_chunks):
		# Repeat last frame if video is shorter than audio
		last_frame = full_frames[-1]
		needed = len(mel_chunks) - len(full_frames)
		while len(full_frames) < len(mel_chunks):
			full_frames.append(last_frame.copy())
		print(f"Extended video by {needed} frames to match audio")
	
	# Ensure exact match
	assert len(full_frames) == len(mel_chunks), f"Frame count mismatch: {len(full_frames)} frames vs {len(mel_chunks)} mel chunks"

	batch_size = args.wav2lip_batch_size
	gen = datagen(full_frames.copy(), mel_chunks)

	print(f'\nStarting inference with batch size: {batch_size}')
	print(f'Total batches to process: {int(np.ceil(float(len(mel_chunks))/batch_size))}')
	print('Loading model... (this may take a moment)')
	
	model = load_model(args.checkpoint_path)
	print("✓ Model loaded successfully")
	
	frame_h, frame_w = full_frames[0].shape[:-1]
	os.makedirs('temp', exist_ok=True)
	out = cv2.VideoWriter('temp/result.avi', 
							cv2.VideoWriter_fourcc(*'DIVX'), fps, (frame_w, frame_h))
	
	print(f'Video writer initialized: {frame_w}x{frame_h} @ {fps} fps')
	print('Starting batch processing...\n')
	
	for i, (img_batch, mel_batch, frames, coords) in enumerate(tqdm(gen, 
											total=int(np.ceil(float(len(mel_chunks))/batch_size)), 
											desc='Processing batches', 
											unit='batch',
											ncols=80)):

		try:
			# Move data to GPU
			img_batch = torch.FloatTensor(np.transpose(img_batch, (0, 3, 1, 2))).to(device)
			mel_batch = torch.FloatTensor(np.transpose(mel_batch, (0, 3, 1, 2))).to(device)

			# Inference on GPU
			with torch.no_grad():
				pred = model(mel_batch, img_batch)

			# Move results back to CPU for processing
			pred = pred.cpu().numpy().transpose(0, 2, 3, 1) * 255.
			
			# Write frames
			for p, f, c in zip(pred, frames, coords):
				y1, y2, x1, x2 = c
				p = cv2.resize(p.astype(np.uint8), (x2 - x1, y2 - y1))
				f[y1:y2, x1:x2] = p
				out.write(f)
		except KeyboardInterrupt:
			print('\n\nProcess interrupted by user.')
			out.release()
			raise
		except Exception as e:
			print(f'\nError processing batch {i}: {e}')
			out.release()
			raise

	out.release()

	print('\nCombining video and audio...')
	# Use high-quality encoding with proper audio sync
	# -shortest ensures video and audio are the same length
	# -map 0:v:0 and -map 1:a:0 explicitly map video and audio streams
	# -c:v copy uses original video codec (faster)
	# -c:a aac with high bitrate for better audio quality
	command = 'ffmpeg -y -i {} -i {} -c:v copy -c:a aac -b:a 192k -strict -2 -shortest -map 0:v:0 -map 1:a:0 {}'.format(
		'temp/result.avi', args.audio, args.outfile)
	
	result = subprocess.call(command, shell=platform.system() != 'Windows')
	
	if result == 0:
		print(f'\n✓ Successfully created lip-synced video: {args.outfile}')
	else:
		print(f'\n⚠ Warning: ffmpeg may have encountered issues. Output saved to: {args.outfile}')

if __name__ == '__main__':
	main()
