#!/usr/bin/env python3
"""Compare top candidate on held-out real simulator JPEGs; not a dataset accuracy test."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import openvino as ov
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('directory', type=Path, help='JPEGs with board probe .bin outputs')
args = parser.parse_args()
root = Path(__file__).resolve().parents[2]
core = ov.Core()
compiled = core.compile_model(core.read_model(root / 'assets/yolov8_640x480.xml'), 'CPU')
rows = []
for image in sorted(args.directory.glob('*.jpg')):
    rgb = np.asarray(Image.open(image).convert('RGB'), dtype=np.float32)
    reference = compiled(rgb.transpose(2, 0, 1)[None] / 255)[0].reshape(14, 6300)
    actual = np.fromfile(image.with_suffix('.bin'), dtype=np.float32).reshape(14, 6300)
    ref_index = np.unravel_index(reference[4:6].argmax(), (2, 6300))[1]
    ax_index = np.unravel_index(actual[4:6].argmax(), (2, 6300))[1]
    # Multiple visible armors can change score ranking after quantization.
    # Match a confident candidate near the reference armor, and retain the global ranking difference.
    global_distance = float(np.linalg.norm(reference[:2, ref_index] - actual[:2, ax_index]))
    distances = np.linalg.norm(actual[:2].T - reference[:2, ref_index], axis=1)
    minimum_score = .7 if reference[4:6, ref_index].max() >= .7 else 0
    nearby = np.flatnonzero((distances < 20) & (actual[4:6].max(axis=0) >= minimum_score))
    matched = bool(len(nearby))
    if matched:
        ax_index = nearby[actual[4:6, nearby].max(axis=0).argmax()]
    ref_pts = reference[6:, ref_index].reshape(4, 2)
    ax_pts = actual[6:, ax_index].reshape(4, 2)
    rows.append({
        'file': image.name, 'jpeg_sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
        'original_score': float(reference[4:6, ref_index].max()),
        'npu_score': float(actual[4:6, ax_index].max()),
        'matched_within_20px': matched,
        'global_top_center_distance_px': global_distance,
        'original_candidates_above_0.7': int((reference[4:6].max(axis=0) >= .7).sum()),
        'npu_candidates_above_0.7': int((actual[4:6].max(axis=0) >= .7).sum()),
        'top_center_distance_px': float(np.linalg.norm(reference[:2, ref_index] - actual[:2, ax_index])),
        'top_keypoint_mean_distance_px': float(np.linalg.norm(ref_pts - ax_pts, axis=1).mean()),
        'original_keypoints': ref_pts.tolist(), 'npu_keypoints': ax_pts.tolist(),
    })
result = {'method': 'reference top candidate matched to highest-scoring NPU candidate within 20px; '
                    'require NPU score >=0.7 when reference passes that threshold; '
                    'also retain global top ranking difference; unlabelled simulator JPEGs; '
                    'not mAP and not proof of numerical equivalence', 'images': rows}
(args.directory / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
