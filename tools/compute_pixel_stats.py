"""Compute per-channel RGB mean/std of a dataset's training split in [0,1] scale.

CPU-only, streaming one image at a time (low memory). The mean/std are meant to
replace INPUT.PIXEL_MEAN / INPUT.PIXEL_STD in configs, which torchvision applies
after ToTensor() (i.e. on [0,1]-scaled tensors).

Usage:
    python tools/compute_pixel_stats.py --root D:/.../transreid_pytorch3/data
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# (height, width) used by the training transform (cfg.INPUT.SIZE_TRAIN).
RESIZE_HW = (256, 128)
DATASETS = {
    'night600': 'night600/bounding_box_train',
    'nightreid': 'NightReID/bounding_box_train',
}


def accumulate(image_dir):
    image_dir = Path(image_dir)
    paths = sorted(image_dir.glob('*.jpg'))
    if not paths:
        raise FileNotFoundError(f'No *.jpg under {image_dir}')
    channel_sum = np.zeros(3, dtype=np.float64)
    channel_sq = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    bad = 0
    for idx, path in enumerate(paths, 1):
        try:
            img = Image.open(path).convert('RGB')
            # PIL.resize takes (width, height); torchvision Resize uses (H, W).
            img = img.resize((RESIZE_HW[1], RESIZE_HW[0]), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float64) / 255.0  # [H, W, 3] in [0,1]
        except Exception:
            bad += 1
            continue
        channel_sum += arr.reshape(-1, 3).sum(axis=0)
        channel_sq += (arr.reshape(-1, 3) ** 2).sum(axis=0)
        pixel_count += arr.shape[0] * arr.shape[1]
        if idx % 2000 == 0:
            print(f'  [{image_dir.parent.name}] processed {idx}/{len(paths)}')
    mean = channel_sum / pixel_count
    var = channel_sq / pixel_count - mean ** 2
    var = np.clip(var, 0.0, None)
    std = np.sqrt(var)
    return dict(images=len(paths), bad=bad, pixels=int(pixel_count),
                mean=mean.tolist(), std=std.tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True, help='Dataset root containing night600/ and NightReID/')
    parser.add_argument('--out', default='tools/dataset_pixel_stats.json')
    args = parser.parse_args()
    root = Path(args.root)
    results = {}
    for name, rel in DATASETS.items():
        image_dir = root / rel
        print(f'== {name}: {image_dir}')
        stats = accumulate(image_dir)
        results[name] = stats
        mean = [f'{v:.5f}' for v in stats['mean']]
        std = [f'{v:.5f}' for v in stats['std']]
        print(f'   PIXEL_MEAN: [{mean[0]}, {mean[1]}, {mean[2]}]')
        print(f'   PIXEL_STD:  [{std[0]}, {std[1]}, {std[2]}]')
        print(f'   images={stats["images"]} bad={stats["bad"]}')
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
