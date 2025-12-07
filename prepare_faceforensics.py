"""Prepare FaceForensics++ or similar datasets into `data/real` and `data/fake` directories.

This script does not download datasets for you. Follow dataset authors' instructions to obtain the videos.

Usage (PowerShell):
  python prepare_faceforensics.py --source /path/to/ffpp --out data --per-video 50

Behavior:
- Looks for subfolders containing videos for original (real) and manipulated (fake) content.
- Extracts up to `--per-video` frames per video into `out/real` and `out/fake`.

Notes:
- FaceForensics++ has different subsets (c23, c40, original). Point `--source` to the dataset root and this script will attempt to locate common paths.
"""
import argparse
import os
import glob
import subprocess
from extract_frames import extract_with_ffmpeg, extract_with_opencv, shutil_which


def find_videos_ffpp(root):
    # Common layout: root/original/videos/*.mp4 and root/manipulated/*/videos/*.mp4
    videos = {'real': [], 'fake': []}
    # original
    orig_pattern = os.path.join(root, 'original', 'videos', '*.mp4')
    videos_paths = glob.glob(orig_pattern)
    videos['real'].extend(videos_paths)
    # manipulated
    manip_pattern = os.path.join(root, 'manipulated', '*', 'videos', '*.mp4')
    videos['fake'].extend(glob.glob(manip_pattern))
    # if empty, try alternative patterns
    if len(videos['real']) == 0:
        videos['real'].extend(glob.glob(os.path.join(root, 'original', '*.mp4')))
    return videos


def prepare(root, out_dir, per_video=50, step=None):
    videos = find_videos_ffpp(root)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    for cls in ['real', 'fake']:
        od = os.path.join(out_dir, cls)
        os.makedirs(od, exist_ok=True)
        vids = videos.get(cls, [])
        print(f'Found {len(vids)} {cls} videos')
        for i, vpath in enumerate(vids):
            vstem = os.path.splitext(os.path.basename(vpath))[0]
            video_out = os.path.join(od, vstem)
            os.makedirs(video_out, exist_ok=True)
            # try ffmpeg first
            ok = False
            if shutil_which('ffmpeg'):
                try:
                    cmd = ['ffmpeg', '-i', vpath]
                    # use extract_frames.py logic via subprocess call
                    if step is not None:
                        vf = f"select='not(mod(n,{step}))'"
                        cmd = ['ffmpeg', '-i', vpath, '-vf', vf, '-vsync', 'vfr', os.path.join(video_out, '%06d.jpg')]
                    else:
                        cmd = ['ffmpeg', '-i', vpath, os.path.join(video_out, '%06d.jpg')]
                    subprocess.check_call(cmd)
                    ok = True
                except Exception:
                    ok = False
            if not ok:
                # fallback to opencv
                try:
                    extract_with_opencv(vpath, video_out, step=step if step is not None else 1, max_frames=per_video)
                    ok = True
                except Exception:
                    ok = False
            # prune to per_video
            files = sorted(glob.glob(os.path.join(video_out, '*.jpg')))
            if len(files) > per_video:
                for f in files[per_video:]:
                    os.remove(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--out', default='data')
    parser.add_argument('--per-video', type=int, default=50)
    parser.add_argument('--step', type=int, default=None, help='Keep every Nth frame')
    args = parser.parse_args()

    prepare(args.source, args.out, per_video=args.per_video, step=args.step)


if __name__ == '__main__':
    main()
