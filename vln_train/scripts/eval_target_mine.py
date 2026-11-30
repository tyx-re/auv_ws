#!/usr/bin/env python3
"""Evaluate the mine-centre target model.

Target layout per frame: [heading_bin, distance, visible]
  * 12 bins cover the camera FOV +-45 deg (7.5 deg each, bin 6 = ahead)
  * distance = horizontal range to the mine centre
  * visible = 1 when the mine centre projects inside the image

Model output (target-only mode): [heading_rad, distance, visibility_prob].

    GR00T_TARGET_HEAD_DIM=14 GR00T_ACTION_LOSS_WEIGHT=0 \
      python eval_target_mine.py --model-path ... --dataset ...
"""
import argparse
import math

import numpy as np
from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.data_config import load_data_config
from gr00t.model.policy import Gr00tPolicy

N_BINS = 12
BIN_WIDTH = math.pi / 24.0   # 7.5 deg
HALF_FOV = math.pi / 4.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def bin_center(b):
    return -HALF_FOV + b * BIN_WIDTH


def heading_to_bin(h):
    return int(max(0, min(N_BINS - 1,
                          round((h + HALF_FOV) / BIN_WIDTH))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--stride', type=int, default=10)
    args = p.parse_args()

    cfg = load_data_config('auv_bot')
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
        video_backend='torchvision_av')
    print('steps', len(ds), 'trajectories', len(ds.trajectory_ids))

    head_err, dist_err = [], []
    pred_bins, gt_bins = [], []
    vis_true, vis_pred = [], []
    for ti in ds.trajectory_ids:
        ti = int(ti)
        T = int(ds.trajectory_lengths[ds.get_trajectory_index(ti)])
        for s in range(0, T, args.stride):
            dp = ds.get_step_data(ti, s)
            _, tgt = policy.get_action(dp)
            pred = np.asarray(tgt['target_pos.target_pos']).reshape(-1)
            true = np.asarray(dp['target_pos.target_pos'][0]).reshape(-1)
            gb = int(round(float(true[0])))
            gt_h = bin_center(gb)
            head_err.append(wrap(float(pred[0]) - gt_h))
            dist_err.append(float(pred[1]) - float(true[1]))
            pred_bins.append(heading_to_bin(float(pred[0])))
            gt_bins.append(gb)
            vis_true.append(int(true[2] > 0.5))
            vis_pred.append(int(pred[2] > 0.5))

    he = np.array(head_err)
    de = np.array(dist_err)
    pb = np.array(pred_bins)
    gb = np.array(gt_bins)
    vt = np.array(vis_true)
    vp = np.array(vis_pred)
    m = vt == 1

    print('\n--- visible frames only (n=%d) ---' % m.sum())
    print('bin accuracy %.3f  majority %.3f' %
          ((pb[m] == gb[m]).mean(),
           np.bincount(gb[m], minlength=N_BINS).max() / max(m.sum(), 1)))
    print('heading MAE %.3f rad (%.1f deg)  RMSE %.3f rad' %
          (np.abs(he[m]).mean(), math.degrees(np.abs(he[m]).mean()),
           math.sqrt((he[m] ** 2).mean())))
    print('distance bias %.3f m  RMSE %.3f m' %
          (de[m].mean(), math.sqrt((de[m] ** 2).mean())))
    print('\nper-bin recall on visible frames:')
    for b in range(N_BINS):
        mb = gb[m] == b
        if mb.sum():
            print(f'  bin {b:2d}: n={mb.sum():4d} recall={np.mean(pb[m][mb]==b):.3f}')

    print('\n--- visibility (all frames) ---')
    tp = int(((vp == 1) & (vt == 1)).sum())
    fp = int(((vp == 1) & (vt == 0)).sum())
    fn = int(((vp == 0) & (vt == 1)).sum())
    tn = int(((vp == 0) & (vt == 0)).sum())
    print('accuracy %.3f  precision %.3f  recall %.3f' %
          ((tp + tn) / len(vt), tp / max(tp + fp, 1), tp / max(tp + fn, 1)))
    print('confusion (rows=gt, cols=pred): [[tn, fp], [fn, tp]] =',
          [[tn, fp], [fn, tp]])


if __name__ == '__main__':
    main()
