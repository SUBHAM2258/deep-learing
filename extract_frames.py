"""Extract frames from videos using ffmpeg (if available) or OpenCV as a fallback.

Usage examples (PowerShell):
  # ffmpeg path must be available in PATH
  python extract_frames.py --input-video input.mp4 --out-dir frames --max-frames 100

  # extract all frames with step=30 (one per second for 30fps video)
  python extract_frames.py --input-video input.mp4 --out-dir frames --step 30

This script writes numbered JPEG frames to `--out-dir`.
"""
import argparse
import os
import subprocess
import sys


def extract_with_ffmpeg(inpath, out_dir, step=None, max_frames=None):
    os.makedirs(out_dir, exist_ok=True)
    # If step is provided, use fps filter approximation: fps = original_fps / step not reliable; use select
    if step is not None:
        # select frames by n modulo step
        vf = f"select='not(mod(n,{step}))'"
        cmd = ['ffmpeg', '-i', inpath, '-vf', vf, '-vsync', 'vfr', os.path.join(out_dir, '%06d.jpg')]
    else:
        cmd = ['ffmpeg', '-i', inpath, os.path.join(out_dir, '%06d.jpg')]
    try:
        # run command
        subprocess.check_call(cmd)
    except Exception as e:
        print('ffmpeg extraction failed:', e)
        return False
    # if max_frames, remove extra
    if max_frames is not None:
        files = sorted([f for f in os.listdir(out_dir) if f.lower().endswith('.jpg')])
        if len(files) > max_frames:
            for f in files[max_frames:]:
                os.remove(os.path.join(out_dir, f))
    return True


def extract_with_opencv(inpath, out_dir, step=1, max_frames=None):
    try:
        import cv2
    except Exception:
        print('OpenCV not available. Install opencv-python or install ffmpeg and make it available in PATH.')
        return False
    os.makedirs(out_dir, exist_ok=True)
    cap = cv2.VideoCapture(inpath)
    idx = 0
    saved = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            outp = os.path.join(out_dir, f"{saved:06d}.jpg")
            cv2.imwrite(outp, frame)
            saved += 1
            if max_frames is not None and saved >= max_frames:
                break
        idx += 1
    cap.release()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-video', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--step', type=int, default=None, help='Keep every Nth frame')
    parser.add_argument('--max-frames', type=int, default=None)
    args = parser.parse_args()

    # Try ffmpeg first
    ok = False
    if shutil_which('ffmpeg'):
        try:
            ok = extract_with_ffmpeg(args.input_video, args.out_dir, step=args.step, max_frames=args.max_frames)
        except Exception:
            ok = False
    if not ok:
        # fallback to OpenCV
        step = args.step if args.step is not None else 1
        ok = extract_with_opencv(args.input_video, args.out_dir, step=step, max_frames=args.max_frames)
    if not ok:
        print('Failed to extract frames. Ensure ffmpeg is installed or install opencv-python.')


def shutil_which(name):
    # quick check for ffmpeg in PATH
    import shutil
    return shutil.which(name) is not None


if __name__ == '__main__':
    main()
