#!/usr/bin/env python3
"""Summarise the mine-centre datasets and compute heading-bin weights.

Target layout per frame is [heading_bin, distance, visible]:
  * 12 bins cover the D456 camera FOV (+-45 deg, 7.5 deg each, bin 6 = ahead)
  * distance is the horizontal range to the mine centre
  * visible = 1 when the mine centre projects inside the 1280x800 image

Run with the system Python plus pyarrow:
    PYTHONNOUSERSITE=1 PYTHONPATH=/home/tyx/vln_libs /usr/bin/python3 \
        tools/vln/dataset_report.py
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = '/media/tyx/UBUNTU 22_0/vln_dataset'
DATASETS = {
    'train300': 'lerobot_mine_train300',
    'val300': 'lerobot_mine_val300',
    'test300': 'lerobot_mine_test300',
    'turn_train': 'lerobot_mine_turn_train',
    'turn_val': 'lerobot_mine_turn_val',
    'turn_test': 'lerobot_mine_turn_test',
}


def read_targets(path):
    vals = []
    for p in sorted(glob.glob(os.path.join(path, 'data/chunk-000/*.parquet'))):
        df = pd.read_parquet(p, columns=['target_pos'])
        vals.append(np.stack(df['target_pos']))
    return np.concatenate(vals)


def summarise(name, path):
    info = json.load(open(os.path.join(path, 'meta/info.json')))
    t = read_targets(path)
    bins = t[:, 0].astype(int)
    dist = t[:, 1]
    vis = t[:, 2] > 0.5
    vis_bins = bins[vis]
    counts = np.bincount(vis_bins, minlength=12)
    row = {
        'name': name,
        'path': path,
        'episodes': info['total_episodes'],
        'frames': info['total_frames'],
        'tasks': info['total_tasks'],
        'visible_fraction': float(vis.mean()),
        'visible_frames': int(vis.sum()),
        'visible_bin_counts': counts.tolist(),
        'distance_mean_visible': float(dist[vis].mean()) if vis.any() else None,
        'distance_std_visible': float(dist[vis].std()) if vis.any() else None,
    }
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=os.path.join(ROOT, 'dataset_manifest.json'))
    args = parser.parse_args()

    rows = {}
    for name, sub in DATASETS.items():
        path = os.path.join(ROOT, sub)
        if not os.path.exists(os.path.join(path, 'meta/info.json')):
            print(f'[skip] {name}: not found')
            continue
        rows[name] = summarise(name, path)
        r = rows[name]
        print(f"{name:12s} episodes={r['episodes']:4d} frames={r['frames']:6d} "
              f"visible={r['visible_fraction']:.2%} dist={r['distance_mean_visible']:.2f}m")

    if 'train300' in rows and 'turn_train' in rows:
        c300 = np.array(rows['train300']['visible_bin_counts'], dtype=float)
        ct = np.array(rows['turn_train']['visible_bin_counts'], dtype=float)
        f300 = c300 / c300.sum()
        ft = ct / ct.sum()
        # Equal dataset sampling: 50 % train300, 50 % turn_train.
        feff = 0.5 * f300 + 0.5 * ft
        weights = np.sqrt(1.0 / np.maximum(feff, 1e-9))
        weights = weights / weights.mean()
        rows['training_mixture'] = {
            'datasets': [os.path.join(ROOT, DATASETS['train300']),
                         os.path.join(ROOT, DATASETS['turn_train'])],
            'sampling': 'equal dataset weights (50/50)',
            'effective_visible_bin_freq': feff.tolist(),
            'class_weights_sqrt_inv': weights.tolist(),
            'class_weights_string': ','.join(f'{w:.3f}' for w in weights),
        }
        print('\neffective visible-bin frequency:')
        for b, f in enumerate(feff):
            print(f'  bin {b:2d}: {f:.4f}  weight {weights[b]:.3f}')
        print('\nGR00T_BIN_WEIGHTS=' + rows['training_mixture']['class_weights_string'])

    with open(args.out, 'w') as fh:
        json.dump(rows, fh, indent=2)
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
