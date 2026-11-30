#!/usr/bin/env python3
"""Evaluate a 6-DoF goal-pose target model and compare with the mine model.

The dataset target is [dx, dy, dz, roll, pitch, yaw]: the goal waypoint
(2.2 m from the mine, facing it) in the robot body frame.  To compare against
the heading/distance model the predicted goal pose is converted to the mine
centre it implies:

    mine_body = goal_body + 2.2 * R_rel[:, 0]

and then projected through the same D456 camera model used to build the
mine-centre datasets.

    GR00T_TARGET_KIND=pose6 GR00T_TARGET_HEAD_DIM=6 GR00T_ACTION_LOSS_WEIGHT=0 \
      python eval_target_pose6.py --model-path ... --dataset ...
"""
import argparse
import math

import numpy as np
from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.experiment.data_config import load_data_config
from gr00t.model.policy import Gr00tPolicy

N_BINS = 12
BIN_WIDTH = math.pi / 24.0
HALF_FOV = math.pi / 4.0
APPROACH = 2.2

CAM_ORIGIN = np.array([0.186, -0.040, -0.015])
_S5 = math.sin(math.radians(5.0))
_C5 = math.cos(math.radians(5.0))
CAM_R_BC = np.array([[0.0, 1.0, 0.0],
                     [-_S5, 0.0, _C5],
                     [_C5, 0.0, _S5]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def bin_center(b):
    return -HALF_FOV + b * BIN_WIDTH


def heading_to_bin(h):
    return int(max(0, min(N_BINS - 1,
                          round((h + HALF_FOV) / BIN_WIDTH))))


def euler_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def pose_to_mine(pose):
    """[dx,dy,dz,roll,pitch,yaw] goal pose -> implied mine centre (body)."""
    pos = np.asarray(pose[:3], dtype=np.float64)
    rot = euler_matrix(float(pose[3]), float(pose[4]), float(pose[5]))
    return pos + APPROACH * rot[:, 0]


def mine_to_camera(mine_body):
    """Mine centre (body) -> bearing, bin, horizontal distance, visible."""
    v_cam = CAM_R_BC @ (mine_body - CAM_ORIGIN)
    z = float(v_cam[2])
    visible = 0
    if z > 1e-6:
        u = 640.0 + 640.0 * v_cam[0] / z
        v = 400.0 + 640.0 * v_cam[1] / z
        if 0.0 <= u < 1280.0 and 0.0 <= v < 800.0:
            visible = 1
        bearing = math.atan2(float(v_cam[0]), z)
    else:
        bearing = math.atan2(float(mine_body[1]), float(mine_body[0]))
    bearing = max(-HALF_FOV, min(HALF_FOV, bearing))
    bin_idx = int(math.floor((bearing + HALF_FOV + BIN_WIDTH * 0.5) / BIN_WIDTH))
    bin_idx = max(0, min(N_BINS - 1, bin_idx))
    dist = float(math.hypot(mine_body[0], mine_body[1]))
    return bearing, bin_idx, dist, visible


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model-path', required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--stride', type=int, default=10)
    args = p.parse_args()

    cfg = load_data_config('auv_bot_pose6')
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

    pos_err, yaw_err, roll_err, pitch_err = [], [], [], []
    head_err, dist_err = [], []
    pred_bins, gt_bins = [], []
    gt_vis = []
    for ti in ds.trajectory_ids:
        ti = int(ti)
        T = int(ds.trajectory_lengths[ds.get_trajectory_index(ti)])
        for s in range(0, T, args.stride):
            dp = ds.get_step_data(ti, s)
            _, tgt = policy.get_action(dp)
            pred = np.asarray(tgt['target_pos.target_pos']).reshape(-1)[:6]
            true = np.asarray(dp['target_pos.target_pos'][0]).reshape(-1)[:6]

            pos_err.append(pred[:3] - true[:3])
            yaw_err.append(wrap(float(pred[5]) - float(true[5])))
            roll_err.append(wrap(float(pred[3]) - float(true[3])))
            pitch_err.append(wrap(float(pred[4]) - float(true[4])))

            _, gbin, gdist, gvis = mine_to_camera(pose_to_mine(true))
            hpred, pbin, pdist, _ = mine_to_camera(pose_to_mine(pred))
            head_err.append(wrap(hpred - bin_center(gbin)))
            dist_err.append(pdist - gdist)
            pred_bins.append(pbin)
            gt_bins.append(gbin)
            gt_vis.append(gvis)

    pe = np.array(pos_err)
    ye = np.array(yaw_err)
    re = np.array(roll_err)
    pie = np.array(pitch_err)
    he = np.array(head_err)
    de = np.array(dist_err)
    pb = np.array(pred_bins)
    gb = np.array(gt_bins)
    vt = np.array(gt_vis)
    m = vt == 1

    print('\n--- 6-DoF pose errors (all frames, n=%d) ---' % len(pe))
    print('position MAE per axis [dx dy dz]: %s m' %
          np.round(np.abs(pe).mean(axis=0), 3).tolist())
    print('position RMSE %.3f m  (3-D)  %.3f m (horizontal)' %
          (math.sqrt((pe ** 2).sum(axis=1).mean()),
           math.sqrt((pe[:, :2] ** 2).sum(axis=1).mean())))
    print('yaw MAE %.1f deg   roll MAE %.1f deg   pitch MAE %.1f deg' %
          (math.degrees(np.abs(ye).mean()),
           math.degrees(np.abs(re).mean()),
           math.degrees(np.abs(pie).mean())))

    print('\n--- derived mine target, GT-visible frames (n=%d) ---' % m.sum())
    print('bin accuracy %.3f  majority %.3f' %
          ((pb[m] == gb[m]).mean(),
           np.bincount(gb[m], minlength=N_BINS).max() / max(m.sum(), 1)))
    print('heading MAE %.3f rad (%.1f deg)  RMSE %.3f rad' %
          (np.abs(he[m]).mean(), math.degrees(np.abs(he[m]).mean()),
           math.sqrt((he[m] ** 2).mean())))
    print('distance bias %.3f m  RMSE %.3f m' %
          (de[m].mean(), math.sqrt((de[m] ** 2).mean())))
    print('\nper-bin recall on GT-visible frames:')
    for b in range(N_BINS):
        mb = gb[m] == b
        if mb.sum():
            print(f'  bin {b:2d}: n={mb.sum():4d} recall={np.mean(pb[m][mb]==b):.3f}')


if __name__ == '__main__':
    main()
