#!/usr/bin/env python3
"""Verify the [heading_bin, distance, visible] labels used for training.

Two independent checks:

1. Recompute the labels from the raw pickle files and compare them with the
   target_pos stored in the converted LeRobot parquet (catches indexing /
   split-mapping bugs).
2. Project the mine centre onto the original D456 image with the exact camera
   extrinsics from ``auv_hybrid.scn`` and draw the 12 bin boundaries, so a
   human can see whether the label points at the mine.

Run with the system python:
    PYTHONNOUSERSITE=1 PYTHONPATH=/home/tyx/vln_libs /usr/bin/python3 \
        tools/vln/verify_heading.py --episodes 0-30 --frames 8
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pickle

import cv2
import numpy as np

import vln_common as vc

SCENE = '/home/tyx/ros2_ws/sim_data/underwater_test/shallow_sea.scn'
RAW = '/media/tyx/UBUNTU 22_0/vln_dataset'
IMG_W, IMG_H = 640, 400          # resolution of the recorded JPEGs
FX = 320.0                       # 90 deg H-FOV on a 640 px wide image
CX, CY = 320.0, 200.0

HALF = math.pi / 4.0
BIN_W = 2.0 * HALF / 12.0


def quat_matrix(q):
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


# Exact sensor pose from auv_hybrid.scn:
#   <origin rpy="1.48 0.0 1.5708" xyz="0.186 -0.040 -0.015"/>
CAM_ORIGIN = np.array([0.186, -0.040, -0.015])
CAM_R = rpy_matrix(1.48, 0.0, 1.5708)   # columns = camera axes in body NED


def label(pkl, mine):
    st = pkl['observation']['state']
    odom = st['odom']
    p0 = np.array(odom['position'], dtype=np.float64)
    r_body = quat_matrix(odom['orientation'])
    mine_c = np.array([mine.x, mine.y, mine.z - 0.15], dtype=np.float64)
    v_body = r_body.T @ (mine_c - p0)
    v_cam = CAM_R.T @ (v_body - CAM_ORIGIN)
    z = float(v_cam[2])
    visible = 0.0
    if z > 1e-6:
        u = CX + FX * v_cam[0] / z
        v = CY + FX * v_cam[1] / z
        if 0.0 <= u < IMG_W and 0.0 <= v < IMG_H:
            visible = 1.0
        bearing = math.atan2(float(v_cam[0]), z)
    else:
        bearing = math.atan2(float(v_body[1]), float(v_body[0]))
    bearing = max(-HALF, min(HALF, bearing))
    bin_idx = int(math.floor((bearing + HALF + BIN_W * 0.5) / BIN_W))
    bin_idx = max(0, min(11, bin_idx))
    dist = float(math.hypot(v_body[0], v_body[1]))
    return np.array([float(bin_idx), dist, visible], np.float32), v_cam


def load_episode(ep_dir):
    pkls = sorted(ep_dir.glob('*.pkl'), key=lambda p: int(p.stem))
    meta = json.loads((ep_dir / 'meta.json').read_text())
    return pkls, meta


def scan_examples(raw, episodes, step, mines_by_name, limit_per_bin=2):
    """Pick frames spread over bins and distances."""
    picks = {b: [] for b in range(12)}
    for ei in episodes:
        ep_dir = raw / f'episode_{ei:04d}'
        if not ep_dir.is_dir():
            continue
        pkls, meta = load_episode(ep_dir)
        mine = mines_by_name.get(meta.get('target'))
        if mine is None:
            continue
        for fp in pkls[::step]:
            data = pickle.load(open(fp, 'rb'))
            t, _ = label(data, mine)
            b = int(t[0])
            if t[2] > 0.5 and len(picks[b]) < limit_per_bin:
                picks[b].append((ep_dir, fp.name, data, mine, t))
    return picks


def draw(img, t, v_cam, mine):
    vis = img.copy()
    bin_idx, dist, visible = t
    z = float(v_cam[2])
    if z > 1e-6:
        u = CX + FX * v_cam[0] / z
        v = CY + FX * v_cam[1] / z
    else:
        u = v = -1
    # bin boundaries: bearing edges at -45 + 7.5*k degrees
    for k in range(13):
        ang = math.radians(-45.0 + 7.5 * k)
        ue = int(round(CX + FX * math.tan(ang)))
        if 0 <= ue < IMG_W:
            col = (60, 60, 60) if k not in (0, 12) else (200, 200, 200)
            cv2.line(vis, (ue, 0), (ue, IMG_H), col, 1, cv2.LINE_AA)
            cv2.putText(vis, str(k), (ue + 3, 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (180, 180, 180), 1, cv2.LINE_AA)
    # straight-ahead line
    cv2.line(vis, (int(CX), 0), (int(CX), IMG_H), (255, 255, 255), 1, cv2.LINE_AA)
    if 0 <= u < IMG_W and 0 <= v < IMG_H:
        cv2.drawMarker(vis, (int(round(u)), int(round(v))), (0, 0, 255),
                       cv2.MARKER_CROSS, 28, 2)
        cv2.circle(vis, (int(round(u)), int(round(v))), 14, (0, 0, 255), 2)
    bearing_deg = math.degrees(math.atan2(float(v_cam[0]), z)) if z > 1e-6 else 0.0
    lines = [f'bin={int(bin_idx)} bearing={bearing_deg:+.1f}deg',
             f'dist={dist:.2f}m visible={int(visible)}',
             f'u={u:.0f} v={v:.0f}  mine={mine.name}']
    for i, txt in enumerate(lines):
        cv2.putText(vis, txt, (8, IMG_H - 52 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def check_parquet(parquet_dir, raw, episodes):
    """Recompute labels from raw pkl and compare with the stored targets."""
    meta_path = os.path.join(parquet_dir, 'meta/vln_episodes.jsonl')
    if not os.path.exists(meta_path):
        print(f'[skip] {parquet_dir}: no vln_episodes.jsonl')
        return
    rows = [json.loads(l) for l in open(meta_path) if l.strip()]
    by_src = {r['source']: r['episode_index'] for r in rows}
    import pyarrow.parquet as pq
    mines_by_name = {m.name: m for m in vc.load_mines(SCENE)}
    for ei in episodes:
        src = f'episode_{ei:04d}'
        if src not in by_src:
            continue
        ep_dir = raw / src
        pkls, meta = load_episode(ep_dir)
        mine = mines_by_name.get(meta.get('target'))
        rec = []
        for fp in pkls:
            data = pickle.load(open(fp, 'rb'))
            rec.append(label(data, mine)[0])
        rec = np.stack(rec)
        out_idx = by_src[src]
        path = os.path.join(parquet_dir, 'data/chunk-000',
                            f'episode_{out_idx:06d}.parquet')
        stored = np.stack(pq.read_table(path, columns=['target_pos'])
                          ['target_pos'].to_pylist())
        diff = np.abs(stored - rec)
        print(f'[parquet] {src} -> ep {out_idx}: frames={len(rec)} '
              f'max|d bin|={diff[:, 0].max():.0f} '
              f'max|d dist|={diff[:, 1].max():.4f} '
              f'max|d vis|={diff[:, 2].max():.0f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=os.path.join(RAW, 'raw_300'))
    ap.add_argument('--episodes', default='0-40')
    ap.add_argument('--step', type=int, default=15)
    ap.add_argument('--frames', type=int, default=8)
    ap.add_argument('--out', default='/tmp/heading_verify')
    ap.add_argument('--parquet-dir',
                    default=os.path.join(RAW, 'lerobot_mine_train300'))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    a, b = (args.episodes.split('-') + [args.episodes])[:2]
    episodes = list(range(int(a), int(b) + 1))
    mines_by_name = {m.name: m for m in vc.load_mines(SCENE)}
    print('mines:', {k: (v.x, v.y, v.z) for k, v in mines_by_name.items()})

    check_parquet(args.parquet_dir, __import__('pathlib').Path(args.raw), episodes)

    picks = scan_examples(__import__('pathlib').Path(args.raw), episodes,
                          args.step, mines_by_name)
    chosen = []
    for b in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]:
        chosen.extend(picks[b][:1])
    chosen = chosen[:args.frames]
    print('chosen bins:', [int(c[4][0]) for c in chosen])

    tiles = []
    for ep_dir, fname, data, mine, t in chosen:
        img = cv2.imread(str(ep_dir / data['observation']['image']['ego']))
        if img is None:
            print('missing image', ep_dir, fname)
            continue
        _, v_cam = label(data, mine)
        vis = draw(img, t, v_cam, mine)
        out = os.path.join(args.out, f'{ep_dir.name}_{fname[:6]}_bin{int(t[0])}.png')
        cv2.imwrite(out, vis)
        tiles.append((vis, os.path.basename(out)))
        print(f'{out}  bin={t[0]:.0f} dist={t[1]:.2f} vis={t[2]:.0f} '
              f'({mine.name})')

    if tiles:
        cols = 2
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.zeros((rows * IMG_H, cols * IMG_W, 3), np.uint8)
        for i, (vis, name) in enumerate(tiles):
            r, c = divmod(i, cols)
            sheet[r * IMG_H:(r + 1) * IMG_H, c * IMG_W:(c + 1) * IMG_W] = vis
        sheet_path = os.path.join(args.out, 'montage.png')
        cv2.imwrite(sheet_path, sheet)
        print('montage:', sheet_path)


if __name__ == '__main__':
    main()
