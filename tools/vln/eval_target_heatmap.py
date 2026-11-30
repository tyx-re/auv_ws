#!/usr/bin/env python3
"""Evaluate the VLM + pixel-heatmap branch.

target output (5 dims): [heading_rad, distance, visibility, u_norm, v_norm]
The first three are the original bin/distance/visibility decode; the last two
come from the spatial heatmap (soft-argmax over a 15x20 grid).

    GR00T_TARGET_KIND=heatmap GR00T_TARGET_HEAD_DIM=14 \
    GR00T_ACTION_LOSS_WEIGHT=0 python eval_target_heatmap.py \
        --model-path ... --dataset ... --stride 10
"""
import argparse
import math

import numpy as np
from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.data_config import load_data_config
from gr00t.model.policy import Gr00tPolicy

N_BINS = 12
BIN_W = 7.5
HALF = 45.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def bin_center(b):
    return -HALF + BIN_W * b


def heading_to_bin(h_deg):
    return int(max(0, min(N_BINS - 1, round((h_deg + HALF) / BIN_W))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--stride', type=int, default=10)
    args = p.parse_args()

    cfg = load_data_config('auv_bot_heatmap')
    policy = Gr00tPolicy(
        model_path=args.model_path,
        modality_config=cfg.modality_config(),
        modality_transform=cfg.transform(),
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        denoising_steps=4, device='cuda:0')
    ds = LeRobotSingleDataset(
        dataset_path=args.dataset,
        modality_configs=cfg.modality_config(),
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        video_backend='decord')
    print('steps', len(ds), 'trajectories', len(ds.trajectory_ids))

    rows = []
    for ti in ds.trajectory_ids:
        ti = int(ti)
        T = int(ds.trajectory_lengths[ds.get_trajectory_index(ti)])
        for s in range(0, T, args.stride):
            dp = ds.get_step_data(ti, s)
            _, tgt = policy.get_action(dp)
            pred = np.asarray(tgt['target_pos.target_pos']).reshape(-1)
            true = np.asarray(dp['target_pos.target_pos'][0]).reshape(-1)
            rows.append((pred, true))

    pred = np.stack([r[0] for r in rows])
    true = np.stack([r[1] for r in rows])
    gb = np.clip(np.round(true[:, 0]).astype(int), 0, N_BINS - 1)
    vis = true[:, 2] > 0.5
    m = vis

    head_deg = np.degrees(pred[:, 0])
    hm_u640 = pred[:, 3] * 640.0
    hm_bearing = np.degrees(np.arctan((hm_u640 - 320.0) / 320.0))

    print(f'\n--- visible frames (n={int(m.sum())}/{len(true)}) ---')
    for name, ang in (('bin-head', head_deg), ('heatmap', hm_bearing)):
        pb = np.array([heading_to_bin(a) for a in ang])
        err = np.abs(ang[m] - np.array([bin_center(b) for b in gb[m]]))
        print(f'{name:8s} bin acc {(pb[m] == gb[m]).mean():.3f}  '
              f'majority {np.bincount(gb[m], minlength=N_BINS).max() / max(m.sum(), 1):.3f}  '
              f'heading MAE {err.mean():.1f} deg')

    de = pred[:, 1] - true[:, 1]
    print(f'distance bias {de[m].mean():.3f} m  RMSE {np.sqrt((de[m] ** 2).mean()):.3f} m')

    vp = pred[:, 2] > 0.5
    vt = vis
    tp = int(((vp == 1) & (vt == 1)).sum())
    fp = int(((vp == 1) & (vt == 0)).sum())
    fn = int(((vp == 0) & (vt == 1)).sum())
    tn = int(((vp == 0) & (vt == 0)).sum())
    print('visibility acc %.3f  precision %.3f  recall %.3f  conf [[%d,%d],[%d,%d]]' %
          ((tp + tn) / len(vt), tp / max(tp + fp, 1), tp / max(tp + fn, 1),
           tn, fp, fn, tp))

    pb = np.array([heading_to_bin(a) for a in hm_bearing])
    print('\nheatmap per-bin recall (visible):')
    for b in range(N_BINS):
        mb = gb[m] == b
        if mb.sum():
            print(f'  bin {b:2d}: n={mb.sum():4d} recall={(pb[m][mb] == b).mean():.3f}')


if __name__ == '__main__':
    main()
