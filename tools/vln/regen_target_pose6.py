#!/usr/bin/env python3
"""Rewrite the target_pos column of the mine datasets as a 6-DoF goal pose.

The videos, states and actions are reused unchanged: the dataset directory is
cloned with hard links (no extra disk) and only the parquet target_pos plus
the meta files are rewritten.

    target_pos = [dx, dy, dz, roll, pitch, yaw]
        goal waypoint (2.2 m from the mine, facing it) expressed in the robot
        body frame, exactly as target_in_body() in vln_convert.py.

Run:
    PYTHONNOUSERSITE=1 PYTHONPATH=/home/tyx/vln_libs:/home/tyx/ros2_ws/tools/vln \
        /usr/bin/python3 tools/vln/regen_target_pose6.py
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vln_convert import target_in_body  # noqa: E402

ROOT = Path('/media/tyx/UBUNTU 22_0/vln_dataset')
TARGET_NAMES = ['dx', 'dy', 'dz', 'roll', 'pitch', 'yaw']
TARGET_DIM = 6

DATASETS = [
    ('lerobot_mine_train300', 'lerobot_pose6_train300', 'raw_300'),
    ('lerobot_mine_val300', 'lerobot_pose6_val300', 'raw_300'),
    ('lerobot_mine_test300', 'lerobot_pose6_test300', 'raw_300'),
    ('lerobot_mine_turn_train', 'lerobot_pose6_turn_train', 'raw_turn'),
    ('lerobot_mine_turn_val', 'lerobot_pose6_turn_val', 'raw_turn'),
    ('lerobot_mine_turn_test', 'lerobot_pose6_turn_test', 'raw_turn'),
]


def episode_targets(ep_dir: Path, expected_rows: int) -> np.ndarray:
    pkls = sorted(ep_dir.glob('*.pkl'), key=lambda p: int(p.stem))
    if len(pkls) != expected_rows:
        raise RuntimeError(f'{ep_dir}: {len(pkls)} pkls vs {expected_rows} rows')
    out = np.empty((len(pkls), TARGET_DIM), dtype=np.float32)
    for i, fp in enumerate(pkls):
        with open(fp, 'rb') as fh:
            data = pickle.load(fh)
        out[i] = target_in_body(data['goal'],
                                data['observation']['state']['odom'])
    return out


def rewrite_parquet(src_path: Path, targets: np.ndarray, dst_path: Path):
    table = pq.read_table(src_path)
    if table.num_rows != len(targets):
        raise RuntimeError(f'{src_path}: {table.num_rows} rows vs {len(targets)}')
    cols = {name: table[name] for name in table.column_names}
    cols['target_pos'] = pa.FixedSizeListArray.from_arrays(
        pa.array(targets.reshape(-1), type=pa.float32()), TARGET_DIM)
    new_table = pa.table({name: cols[name] for name in table.column_names})
    pq.write_table(new_table, dst_path)


def update_meta(dst: Path, all_targets: list[np.ndarray]):
    info_path = dst / 'meta/info.json'
    info = json.loads(info_path.read_text())
    info['features']['target_pos'] = {
        'dtype': 'float32', 'shape': [TARGET_DIM], 'names': TARGET_NAMES,
    }
    tmp = info_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(info, indent=2))
    os.replace(tmp, info_path)

    mod_path = dst / 'meta/modality.json'
    mod = json.loads(mod_path.read_text())
    mod['target_pos'] = {'target_pos': {'start': 0, 'end': TARGET_DIM}}
    tmp = mod_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(mod, indent=4))
    os.replace(tmp, mod_path)

    stats_path = dst / 'meta/stats.json'
    stats = json.loads(stats_path.read_text())
    t = np.concatenate(all_targets, axis=0).astype(np.float64)
    stats['target_pos'] = {
        'max': np.max(t, axis=0).tolist(),
        'min': np.min(t, axis=0).tolist(),
        'mean': np.mean(t, axis=0).tolist(),
        'std': np.std(t, axis=0).tolist(),
        'q01': np.quantile(t, 0.01, axis=0).tolist(),
        'q99': np.quantile(t, 0.99, axis=0).tolist(),
    }
    tmp = stats_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(stats, indent=2))
    os.replace(tmp, stats_path)


def convert(name: str, out_name: str, raw_dir: str, stage_root: Path):
    src = ROOT / name
    dst = stage_root / out_name
    if dst.exists():
        shutil.rmtree(dst)
    (dst / 'data/chunk-000').mkdir(parents=True)
    shutil.copytree(src / 'meta', dst / 'meta')

    episodes = [json.loads(l) for l in
                (src / 'meta/episodes.jsonl').read_text().splitlines() if l]
    vln_rows = [json.loads(l) for l in
                (src / 'meta/vln_episodes.jsonl').read_text().splitlines() if l]
    by_idx = {r['episode_index']: r for r in vln_rows}

    all_targets = []
    for ep in episodes:
        idx = ep['episode_index']
        src_ep = by_idx[idx]['source']
        targets = episode_targets(ROOT / raw_dir / src_ep, ep['length'])
        all_targets.append(targets)
        src_parquet = src / 'data/chunk-000' / f'episode_{idx:06d}.parquet'
        dst_parquet = dst / 'data/chunk-000' / f'episode_{idx:06d}.parquet'
        rewrite_parquet(src_parquet, targets, dst_parquet)
    update_meta(dst, all_targets)
    n = sum(len(t) for t in all_targets)
    print(f'[done] {out_name}: {len(episodes)} episodes, {n} frames')


def main():
    stage_root = Path(sys.argv[1] if len(sys.argv) > 1 else '/tmp/pose6_stage')
    stage_root.mkdir(parents=True, exist_ok=True)
    for name, out_name, raw_dir in DATASETS:
        convert(name, out_name, raw_dir, stage_root)
    print(f'staged under {stage_root}')


if __name__ == '__main__':
    main()
