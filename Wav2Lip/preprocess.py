import sys
import warnings

if sys.version_info[0] < 3 and sys.version_info[1] < 2:
	raise Exception("Must be using >= Python 3.2")

# Suppress deprecation warnings from third-party libraries (librosa uses deprecated pkg_resources)
warnings.filterwarnings('ignore', message='.*pkg_resources is deprecated.*', category=UserWarning)

from os import listdir, path, makedirs
import urllib.request
import urllib.error

def download_s3fd_model():
	"""Download the S3FD face detection model if it doesn't exist."""
	model_path = path.join('face_detection', 'detection', 'sfd', 's3fd.pth')
	
	# Check if file already exists
	if path.isfile(model_path):
		return
	
	# Create directories if they don't exist
	model_dir = path.dirname(model_path)
	if not path.exists(model_dir):
		makedirs(model_dir, exist_ok=True)
	
	# Try multiple download sources (in order of preference)
	download_urls = [
		'https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth',  # Direct download (most reliable)
		'https://drive.google.com/uc?id=1T0eSx-BiAHcCY2aZyTDYw6Dq8TzQ3x3R',  # Google Drive (backup)
	]
	
	print("Downloading s3fd.pth (face detection model)... please wait.")
	
	# Try using requests first (more reliable)
	try:
		import requests
	except ImportError:
		# Fallback to urllib if requests is not available
		print("Note: 'requests' library not found. Using urllib.")
		for url in download_urls:
			try:
				print(f"Trying to download from: {url}")
				urllib.request.urlretrieve(url, model_path)
				print(f"Successfully downloaded s3fd.pth to {model_path}")
				return
			except Exception as e:
				print(f"Failed with urllib: {str(e)}")
				continue
		raise FileNotFoundError(
			f'Failed to download s3fd.pth from all sources. '
			f'Please manually download from one of these URLs:\n'
			f'1. https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth\n'
			f'2. https://drive.google.com/uc?id=1T0eSx-BiAHcCY2aZyTDYw6Dq8TzQ3x3R\n'
			f'And save it to: {model_path}'
		)
	
	# Try each URL with requests
	for url in download_urls:
		try:
			print(f"Trying to download from: {url}")
			session = requests.Session()
			
			# For Google Drive, handle virus scan warning
			if 'drive.google.com' in url:
				file_id = url.split('id=')[-1]
				response = session.get(f'https://drive.google.com/uc?export=download&id={file_id}', stream=True)
				
				# Handle Google Drive virus scan warning
				for key, value in response.cookies.items():
					if key.startswith('download_warning'):
						url = f'https://drive.google.com/uc?export=download&confirm={value}&id={file_id}'
						response = session.get(url, stream=True)
						break
			else:
				response = session.get(url, stream=True)
			
			response.raise_for_status()
			
			# Get file size if available
			total_size = int(response.headers.get('content-length', 0))
			
			# Download with progress
			downloaded = 0
			with open(model_path, 'wb') as f:
				for chunk in response.iter_content(chunk_size=8192):
					if chunk:
						f.write(chunk)
						downloaded += len(chunk)
						if total_size > 0:
							percent = (downloaded / total_size) * 100
							print(f"\rProgress: {percent:.1f}%", end='', flush=True)
			
			print(f"\nSuccessfully downloaded s3fd.pth to {model_path}")
			return
			
		except Exception as e:
			print(f"Failed: {str(e)}")
			continue
	
	# If all URLs failed
	raise FileNotFoundError(
		f'Failed to download s3fd.pth from all sources. '
		f'Please manually download from one of these URLs:\n'
		f'1. https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth\n'
		f'2. https://drive.google.com/uc?id=1T0eSx-BiAHcCY2aZyTDYw6Dq8TzQ3x3R\n'
		f'And save it to: {model_path}'
	)

# Check and download model if needed
download_s3fd_model()

import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import argparse, os, cv2, traceback, subprocess
from tqdm import tqdm
from glob import glob
import audio
from hparams import hparams as hp

import face_detection

parser = argparse.ArgumentParser()

parser.add_argument('--ngpu', help='Number of GPUs across which to run in parallel', default=1, type=int)
parser.add_argument('--batch_size', help='Single GPU Face detection batch size', default=32, type=int)
parser.add_argument("--data_root", help="Root folder of the LRS2 dataset", required=True)
parser.add_argument("--preprocessed_root", help="Root folder of the preprocessed dataset", required=True)

args = parser.parse_args()

fa = [face_detection.FaceAlignment(face_detection.LandmarksType._2D, flip_input=False, 
									device='cuda:{}'.format(id)) for id in range(args.ngpu)]

template = 'ffmpeg -loglevel panic -y -i {} -strict -2 {}'
# template2 = 'ffmpeg -hide_banner -loglevel panic -threads 1 -y -i {} -async 1 -ac 1 -vn -acodec pcm_s16le -ar 16000 {}'

def process_video_file(vfile, args, gpu_id):
	video_stream = cv2.VideoCapture(vfile)
	
	frames = []
	while 1:
		still_reading, frame = video_stream.read()
		if not still_reading:
			video_stream.release()
			break
		frames.append(frame)
	
	vidname = os.path.basename(vfile).split('.')[0]
	# Use os.path for cross-platform compatibility instead of hardcoded '/'
	dirname = os.path.basename(os.path.dirname(vfile))

	fulldir = path.join(args.preprocessed_root, dirname, vidname)
	os.makedirs(fulldir, exist_ok=True)

	batches = [frames[i:i + args.batch_size] for i in range(0, len(frames), args.batch_size)]

	i = -1
	for fb in batches:
		preds = fa[gpu_id].get_detections_for_batch(np.asarray(fb))

		for j, f in enumerate(preds):
			i += 1
			if f is None:
				continue

			x1, y1, x2, y2 = f
			cv2.imwrite(path.join(fulldir, '{}.jpg'.format(i)), fb[j][y1:y2, x1:x2])

def process_audio_file(vfile, args):
	vidname = os.path.basename(vfile).split('.')[0]
	# Use os.path for cross-platform compatibility instead of hardcoded '/'
	dirname = os.path.basename(os.path.dirname(vfile))

	fulldir = path.join(args.preprocessed_root, dirname, vidname)
	os.makedirs(fulldir, exist_ok=True)

	wavpath = path.join(fulldir, 'audio.wav')

	command = template.format(vfile, wavpath)
	subprocess.call(command, shell=True)

	
def mp_handler(job):
	vfile, args, gpu_id = job
	try:
		process_video_file(vfile, args, gpu_id)
	except KeyboardInterrupt:
		exit(0)
	except:
		traceback.print_exc()
		
def main(args):
	print('Started processing for {} with {} GPUs'.format(args.data_root, args.ngpu))

	filelist = glob(path.join(args.data_root, '*/*.mp4'))

	jobs = [(vfile, args, i%args.ngpu) for i, vfile in enumerate(filelist)]
	p = ThreadPoolExecutor(args.ngpu)
	futures = [p.submit(mp_handler, j) for j in jobs]
	_ = [r.result() for r in tqdm(as_completed(futures), total=len(futures))]

	print('Dumping audios...')

	for vfile in tqdm(filelist):
		try:
			process_audio_file(vfile, args)
		except KeyboardInterrupt:
			exit(0)
		except:
			traceback.print_exc()
			continue

if __name__ == '__main__':
	main(args)