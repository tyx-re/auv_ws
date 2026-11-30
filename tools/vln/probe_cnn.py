#!/usr/bin/env python3
"""Probe: does the ego image alone carry the target heading signal?

Trains a small CNN on the D456 colour frames (no VLM, no instruction, no
state) to predict the 12-way heading bin, and evaluates on the same test
splits used for the VLM.  If this beats the majority baseline by a wide
margin the image has the signal and the VLM target head is the bottleneck;
if it also collapses to the centre bin the data is the bottleneck.

Run on the GPU host:
    python probe_cnn.py --build --train
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path('/root/gpufree-data/vln_dataset')
CACHE = Path('/root/gpufree-data/probe_cache')
W, H = 160, 120
N_BINS = 12
BIN_W = 7.5
HALF = 45.0


def bin_center(b):
    return -HALF + BIN_W * b


def dataset_frames(root: Path):
    """Yield (episode_index, video_path, parquet_path, length)."""
    episodes = [json.loads(l) for l in
                (root / 'meta/episodes.jsonl').read_text().splitlines() if l]
    for ep in episodes:
        idx = ep['episode_index']
        yield (idx,
               root / f'videos/chunk-000/observation.images.ego/'
                      f'episode_{idx:06d}.mp4',
               root / f'data/chunk-000/episode_{idx:06d}.parquet',
               ep['length'])


def build_cache(name, roots):
    out_img = CACHE / f'{name}_img.npy'
    out_tgt = CACHE / f'{name}_tgt.npy'
    total = 0
    for root in roots:
        for _, _, _, length in dataset_frames(root):
            total += length
    CACHE.mkdir(parents=True, exist_ok=True)
    imgs = np.lib.format.open_memmap(out_img, mode='w+', dtype=np.uint8,
                                     shape=(total, H, W, 3))
    tgts = np.zeros((total, 3), np.float32)
    i = 0
    for root in roots:
        for idx, vpath, ppath, length in dataset_frames(root):
            table = pq.read_table(ppath, columns=['target_pos'])
            t = np.stack(table['target_pos'].to_pylist()).astype(np.float32)
            cap = cv2.VideoCapture(str(vpath))
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
            n = min(length, len(frames), len(t))
            if n < length:
                print(f'[warn] {vpath}: video={len(frames)} rows={len(t)} '
                      f'len={length}, using {n}')
            for k in range(n):
                imgs[i] = cv2.resize(frames[k], (W, H),
                                     interpolation=cv2.INTER_AREA)
                tgts[i] = t[k]
                i += 1
    imgs.flush()
    np.save(out_tgt, tgts[:i])
    print(f'[cache] {name}: {i} frames -> {out_img}')


class FrameDataset(Dataset):
    def __init__(self, img_path, tgt_path, index):
        self.imgs = np.load(img_path, mmap_mode='r')
        self.tgts = np.load(tgt_path)
        self.index = index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i = self.index[k]
        img = self.imgs[i].astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        x = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        b = int(round(float(self.tgts[i, 0])))
        b = max(0, min(N_BINS - 1, b))
        return x, b


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, 2, 1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.2),
                                nn.Linear(256, N_BINS))

    def forward(self, x):
        return self.fc(self.pool(self.features(x)))


def visible_index(tgt_path):
    t = np.load(tgt_path)
    return np.nonzero(t[:, 2] > 0.5)[0], t


def train(args):
    tr_vis, tr_t = visible_index(CACHE / 'train_tgt.npy')
    counts = np.bincount(tr_t[tr_vis, 0].astype(int), minlength=N_BINS)
    w = np.sqrt(1.0 / np.maximum(counts, 1))
    w = w / w.mean()
    print('train visible bins:', counts.tolist())
    print('class weights:', np.round(w, 3).tolist())

    ds = FrameDataset(CACHE / 'train_img.npy', CACHE / 'train_tgt.npy', tr_vis)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, drop_last=True,
                    persistent_workers=args.workers > 0)
    model = SmallCNN().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            weight_decay=1e-4)
    steps = len(dl) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    cw = torch.tensor(w, dtype=torch.float32, device='cuda')

    evals = {}
    for name in ('test300', 'turn_test'):
        vis, t = visible_index(CACHE / f'{name}_tgt.npy')
        evals[name] = (FrameDataset(CACHE / f'{name}_img.npy',
                                    CACHE / f'{name}_tgt.npy', vis), t, vis)

    for ep in range(args.epochs):
        model.train()
        tot = correct = 0
        loss_sum = 0.0
        for x, b in dl:
            x, b = x.cuda(), b.cuda()
            logits = model(x)
            loss = F.cross_entropy(logits, b, weight=cw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(b)
            correct += (logits.argmax(1) == b).sum().item()
            tot += len(b)
        msg = (f'ep {ep + 1:02d}  loss {loss_sum / max(tot, 1):.4f}  '
               f'train_acc {correct / max(tot, 1):.3f}')
        for name, (eds, t, vis) in evals.items():
            acc, mae, _ = evaluate(model, eds, t[vis], args.batch)
            msg += f'  {name}_acc {acc:.3f} mae {mae:.1f}'
            if ep == args.epochs - 1:
                evals[name] = (eds, t, vis)
        print(msg, flush=True)

    print('\n===== final =====')
    for name, (eds, t, vis) in evals.items():
        acc, mae, pb = evaluate(model, eds, t[vis], args.batch)
        gb = np.clip(np.round(t[vis, 0]).astype(int), 0, N_BINS - 1)
        majority = np.bincount(gb, minlength=N_BINS).max() / len(gb)
        print(f'[{name}] visible n={len(gb)}  bin acc {acc:.3f}  '
              f'majority {majority:.3f}  heading MAE {mae:.1f} deg')
        for b in range(N_BINS):
            mb = gb == b
            if mb.sum():
                print(f'  bin {b:2d}: n={mb.sum():4d} '
                      f'recall={np.mean(pb[mb] == b):.3f}')


@torch.no_grad()
def evaluate(model, ds, tgt, batch):
    model.eval()
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2)
    preds = []
    for x, _ in dl:
        preds.append(model(x.cuda()).argmax(1).cpu().numpy())
    pb = np.concatenate(preds)
    gb = np.clip(np.round(tgt[:, 0]).astype(int), 0, N_BINS - 1)
    acc = float((pb == gb).mean())
    mae = float(np.abs(bin_center(pb) - bin_center(gb)).mean())
    return acc, mae, pb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--train', action='store_true')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()
    if args.build:
        build_cache('train', [ROOT / 'lerobot_mine_train300',
                              ROOT / 'lerobot_mine_turn_train'])
        build_cache('test300', [ROOT / 'lerobot_mine_test300'])
        build_cache('turn_test', [ROOT / 'lerobot_mine_turn_test'])
    if args.train:
        train(args)


if __name__ == '__main__':
    main()
