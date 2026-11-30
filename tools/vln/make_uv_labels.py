#!/usr/bin/env python3
"""Generate per-frame target pixel labels for the RGB heatmap probe.

The LeRobot dataset does not store the robot pose, so the target's image
coordinate is recomputed from the raw pkl files (odom + scene mine) with the
same D456 camera model used for the [bin, distance, visible] labels.

Output for each split (train / test300 / turn_test), aligned with the image
cache built by probe_cnn.py:

    [u640, v640, distance, visible, heading_bin]   (float32, N x 5)

Run with the system python + pyarrow:
    PYTHONNOUSERSITE=1 PYTHONPATH=/home/tyx/vln_libs:/home/tyx/ros2_ws/tools/vln \
        /usr/bin/python3 tools/vln/make_uv_labels.py
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vln_common as vc  # noqa: E402

ROOT = Path('/media/tyx/UBUNTU 22_0/vln_dataset')
CACHE = Path('/root/gpufree-data/probe_cache')   # only for the shape check
SCENE = '/home/tyx/ros2_ws/sim_data/underwater_test/shallow_sea.scn'

CAM_ORIGIN = np.array([0.186, -0.040, -0.015])
_S5 = math.sin(math.radians(5.0))
_C5 = math.cos(math.radians(5.0))
CAM_R_BC = np.array([[0.0, 1.0, 0.0],
                     [-_S5, 0.0, _C5],
                     [_C5, 0.0, _S5]])
HALF = math.pi / 4.0
BIN_W = 2.0 * HALF / 12.0

SPLITS = {
    'train': [('lerobot_mine_train300', 'raw_300'),
              ('lerobot_mine_turn_train', 'raw_turn')],
    'test300': [('lerobot_mine_test300', 'raw_300')],
    'turn_test': [('lerobot_mine_turn_test', 'raw_turn')],
}


def quat_matrix(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def frame_label(pkl, mine):
    odom = pkl['observation']['state']['odom']
    p0 = np.array(odom['position'], dtype=np.float64)
    r_body = quat_matrix(odom['orientation'])
    mine_c = np.array([mine.x, mine.y, mine.z - 0.15], dtype=np.float64)
    v_body = r_body.T @ (mine_c - p0)
    v_cam = CAM_R_BC @ (v_body - CAM_ORIGIN)
    z = float(v_cam[2])
    u = v = -1.0
    visible = 0.0
    if z > 1e-6:
        u = 320.0 + 320.0 * v_cam[0] / z
        v = 200.0 + 320.0 * v_cam[1] / z
        if 0.0 <= u < 640.0 and 0.0 <= v < 400.0:
            visible = 1.0
        bearing = math.atan2(float(v_cam[0]), z)
    else:
        bearing = math.atan2(float(v_body[1]), float(v_body[0]))
    bearing = max(-HALF, min(HALF, bearing))
    bin_idx = int(math.floor((bearing + HALF + BIN_W * 0.5) / BIN_W))
    bin_idx = max(0, min(11, bin_idx))
    dist = float(math.hypot(v_body[0], v_body[1]))
    return np.array([u, v, dist, visible, float(bin_idx)], np.float32)


def split_labels(parts, mines):
    out = []
    for name, raw_dir in parts:
        ds = ROOT / name
        episodes = [json.loads(l) for l in
                    (ds / 'meta/episodes.jsonl').read_text().splitlines() if l]
        vln = [json.loads(l) for l in
               (ds / 'meta/vln_episodes.jsonl').read_text().splitlines() if l]
        by_idx = {r['episode_index']: r for r in vln}
        for ep in episodes:
            idx = ep['episode_index']
            src = by_idx[idx]['source']
            pkls = sorted((ROOT / raw_dir / src).glob('*.pkl'),
                          key=lambda p: int(p.stem))
            n = min(ep['length'], len(pkls))
            if n != ep['length']:
                print(f'[warn] {name}/{src}: {len(pkls)} pkls vs {ep["length"]}')
            meta = json.loads((ROOT / raw_dir / src / 'meta.json').read_text())
            mine = mines.get(meta.get('target'))
            if mine is None:
                raise RuntimeError(f'unknown target {meta.get("target")}')
            for fp in pkls[:n]:
                with open(fp, 'rb') as fh:
                    out.append(frame_label(pickle.load(fh), mine))
    return np.stack(out)


def main():
    mines = {m.name: m for m in vc.load_mines(SCENE)}
    for split, parts in SPLITS.items():
        labels = split_labels(parts, mines)
        out = Path('/tmp') / f'{split}_uv.npy'
        np.save(out, labels)
        cache = CACHE / f'{split}_img.npy'
        try:
            n_cache = (np.load(cache, mmap_mode='r').shape[0]
                       if cache.exists() else -1)
        except (PermissionError, OSError):
            n_cache = -1
        vis = labels[:, 3] > 0.5
        print(f'[{split}] labels={len(labels)} cache={n_cache} '
              f'visible={vis.mean():.3f} -> {out}')
        if n_cache >= 0 and n_cache != len(labels):
            print(f'[ERROR] length mismatch for {split}')


if __name__ == '__main__':
    main()
