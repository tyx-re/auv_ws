#!/usr/bin/env python3
"""Create heatmap-variant LeRobot datasets in place on the GPU host.

Clones each mine dataset with hard links (ext4) and rewrites target_pos to
5 dims [bin, distance, visible, u_norm, v_norm] from the pixel labels in
probe_cache/*_uv.npy.  Videos/states/actions are shared.

Run on the GPU host.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path('/root/gpufree-data/vln_dataset')
CACHE = Path('/root/gpufree-data/probe_cache')
NAMES = ['bin', 'distance', 'visible', 'u_norm', 'v_norm']

# (source, dest, uv file, offset into the uv file)
PAIRS = [
    ('lerobot_mine_train300', 'lerobot_heatmap_train300', 'train_uv.npy', 0),
    ('lerobot_mine_turn_train', 'lerobot_heatmap_turn_train', 'train_uv.npy', 38431),
    ('lerobot_mine_test300', 'lerobot_heatmap_test300', 'test300_uv.npy', 0),
    ('lerobot_mine_turn_test', 'lerobot_heatmap_turn_test', 'turn_test_uv.npy', 0),
]


def convert(src_name, dst_name, uv_name, offset):
    src = ROOT / src_name
    dst = ROOT / dst_name
    uv = np.load(CACHE / uv_name)
    if dst.exists():
        shutil.rmtree(dst)
    subprocess.run(['cp', '-al', str(src), str(dst)], check=True)
    episodes = [json.loads(l) for l in
                (src / 'meta/episodes.jsonl').read_text().splitlines() if l]
    i = offset
    all_t = []
    bin_mismatch = 0
    for ep in episodes:
        idx = ep['episode_index']
        n = ep['length']
        seg = uv[i:i + n]
        i += n
        vis = seg[:, 3]
        u = np.where(vis > 0.5, seg[:, 0] / 640.0, 0.5)
        v = np.where(vis > 0.5, seg[:, 1] / 400.0, 0.5)
        tgt = np.stack([seg[:, 4], seg[:, 2], vis, u, v], axis=1).astype(np.float32)
        all_t.append(tgt)
        path = dst / 'data/chunk-000' / f'episode_{idx:06d}.parquet'
        table = pq.read_table(path)
        old = np.stack(table['target_pos'].to_pylist())
        bin_mismatch += int((np.round(old[:, 0]) != np.round(seg[:, 4])).sum())
        cols = {name: table[name] for name in table.column_names}
        cols['target_pos'] = pa.FixedSizeListArray.from_arrays(
            pa.array(tgt.reshape(-1), type=pa.float32()), 5)
        new = pa.table(cols)
        tmp = path.with_suffix('.parquet.tmp')
        pq.write_table(new, tmp)
        os.replace(tmp, path)
    if i != offset + sum(e['length'] for e in episodes):
        raise RuntimeError(f'{dst_name}: uv range mismatch')
    all_t = np.concatenate(all_t)
    t = all_t.astype(np.float64)

    info_path = dst / 'meta/info.json'
    info = json.loads(info_path.read_text())
    info['features']['target_pos'] = {'dtype': 'float32', 'shape': [5],
                                      'names': NAMES}
    tmp = info_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(info, indent=2))
    os.replace(tmp, info_path)

    mod_path = dst / 'meta/modality.json'
    mod = json.loads(mod_path.read_text())
    mod['target_pos'] = {'target_pos': {'start': 0, 'end': 5}}
    tmp = mod_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(mod, indent=4))
    os.replace(tmp, mod_path)

    stats_path = dst / 'meta/stats.json'
    stats = json.loads(stats_path.read_text())
    stats['target_pos'] = {
        'max': np.max(t, axis=0).tolist(), 'min': np.min(t, axis=0).tolist(),
        'mean': np.mean(t, axis=0).tolist(), 'std': np.std(t, axis=0).tolist(),
        'q01': np.quantile(t, 0.01, axis=0).tolist(),
        'q99': np.quantile(t, 0.99, axis=0).tolist(),
    }
    tmp = stats_path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(stats, indent=2))
    os.replace(tmp, stats_path)
    print(f'[done] {dst_name}: {len(episodes)} eps, {len(all_t)} frames, '
          f'bin mismatch vs old={bin_mismatch}')


if __name__ == '__main__':
    for a, b, c, d in PAIRS:
        convert(a, b, c, d)
