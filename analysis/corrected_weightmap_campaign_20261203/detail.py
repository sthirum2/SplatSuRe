"""Measure how much final-raster detail error remains after fitting image-wide luminance gain."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

OUT = Path(__file__).resolve().parent / 'results'
WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

def bands(path):
    with Image.open(path) as image:
        assert image.mode == 'RGB' and image.size == (1959, 1091)
        luma = np.asarray(image, dtype=np.float32) @ (WEIGHTS / 255)
    low = gaussian_filter(luma, sigma=1.5)
    return low, luma - low

def score(prediction, reference):
    low, high = bands(prediction)
    gt_low, gt_high = bands(reference)
    centered = low - low.mean()
    variance = np.square(centered).sum(dtype=np.float64)
    gain = float((centered * (gt_low - gt_low.mean())).sum(dtype=np.float64) / variance) if variance else 0.
    return {
        'contrast_aligned_fine_luma_mae': float(np.abs(gain * high - gt_high).mean()),
        'low_luma_mae': float(np.abs(low - gt_low).mean()),
        'luminance_gain': gain,
    }

def main():
    stages = json.loads((OUT / 'campaign.json').read_text())
    result = OUT / 'stage4_contrast_aligned_detail.json'
    arms = json.loads(result.read_text()) if result.exists() else {}
    for arm, row in stages['4'].items():
        if arm in arms:
            continue
        renders = Path(row['renders'])
        gt = Path(row['gt'])
        entries = {name: score(renders / name, gt / name) for name in sorted(row['camera_metrics'])}
        arms[arm] = {'per_camera': entries,
                     'aggregate': {key: float(np.mean([r[key] for r in entries.values()]))
                                   for key in next(iter(entries.values()))}}
    result.write_text(json.dumps(arms, indent=2) + '\n')

if __name__ == '__main__':
    main()
