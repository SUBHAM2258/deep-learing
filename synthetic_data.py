"""Generate a small synthetic dataset for quick testing.

Creates `data/real` and `data/fake` directories with simple images.
Real images: colored circles; Fake images: same circles but color-shifted and with a small square overlay.
"""
import os
from PIL import Image, ImageDraw
import random


def make_dirs(base='data', n_real=50, n_fake=50, size=224):
    real_dir = os.path.join(base, 'real')
    fake_dir = os.path.join(base, 'fake')
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)
    for i in range(n_real):
        img = Image.new('RGB', (size, size), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        # random circle
        cx = random.randint(40, size-40)
        cy = random.randint(40, size-40)
        r = random.randint(20, 50)
        color = (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200))
        draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=color)
        fname = os.path.join(real_dir, f'real_{i:03d}.png')
        img.save(fname)

    for i in range(n_fake):
        img = Image.new('RGB', (size, size), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        cx = random.randint(40, size-40)
        cy = random.randint(40, size-40)
        r = random.randint(20, 50)
        # color-shifted
        color = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
        draw.ellipse((cx-r, cy-r, cx+r, cy+r), fill=color)
        # add small square overlay to simulate artifact
        sx = random.randint(0, size-30)
        sy = random.randint(0, size-30)
        draw.rectangle((sx, sy, sx+20, sy+20), fill=(random.randint(0,255), random.randint(0,255), random.randint(0,255)))
        fname = os.path.join(fake_dir, f'fake_{i:03d}.png')
        img.save(fname)


if __name__ == '__main__':
    print('Generating synthetic dataset in data/ (real/, fake/)')
    make_dirs(n_real=80, n_fake=80)
    print('Done')
