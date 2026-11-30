#!/usr/bin/env python3
"""Probe RGB / sonar / RGB+sonar for target heading prediction.

Same small-CNN probe as probe_cnn.py but compares three modality setups:

    rgb     : D456 colour frame only
    sonar   : FLS intensity frame only
    dual    : two separate CNN branches, features concatenated

Training/eval frames and labels are identical to probe_cnn.py (camera-visible
frames, 12 heading bins).  Sonar frames are cropped to the letterbox content
(rows 38:202 of the stored 320x240 video) before resizing, so the black bars
do not waste pixels.

Run on the GPU host:
    python probe_fusion.py --build --train
"""
from __future__ import annotations

import argparse
import json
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
SONAR_TOP, SONAR_BOT = 38, 202     # letterbox content rows in the 320x240 video
N_BINS = 12
BIN_W = 7.5
HALF = 45.0


def bin_center(b):
    return -HALF + BIN_W * b


def dataset_frames(root: Path):
    episodes = [json.loads(l) for l in
                (root / 'meta/episodes.jsonl').read_text().splitlines() if l]
    for ep in episodes:
        idx = ep['episode_index']
        yield (root / f'videos/chunk-000/observation.images.sonar/'
                      f'episode_{idx:06d}.mp4',
               root / f'data/chunk-000/episode_{idx:06d}.parquet',
               ep['length'])


def build_sonar_cache(name, roots):
    out_img = CACHE / f'{name}_sonar.npy'
    total = sum(length for root in roots
                for _, _, length in dataset_frames(root))
    imgs = np.lib.format.open_memmap(out_img, mode='w+', dtype=np.uint8,
                                     shape=(total, H, W, 3))
    i = 0
    for root in roots:
        for vpath, ppath, length in dataset_frames(root):
            cap = cv2.VideoCapture(str(vpath))
            frames = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(fr)
            cap.release()
            n = min(length, len(frames))
            if n < length:
                print(f'[warn] {vpath}: video={len(frames)} len={length}')
            for k in range(n):
                crop = frames[k][SONAR_TOP:SONAR_BOT]
                imgs[i] = cv2.resize(crop, (W, H),
                                     interpolation=cv2.INTER_AREA)
                i += 1
    imgs.flush()
    print(f'[cache] {name}_sonar: {i} frames -> {out_img}')


class PairDataset(Dataset):
    def __init__(self, rgb_path, sonar_path, tgt_path, index, use_sonar):
        self.rgb = np.load(rgb_path, mmap_mode='r') if rgb_path else None
        self.sonar = np.load(sonar_path, mmap_mode='r')
        self.tgts = np.load(tgt_path)
        self.index = index
        self.use_sonar = use_sonar

    def __len__(self):
        return len(self.index)

    def _img(self, arr, i):
        x = arr[i].astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return torch.from_numpy(x).permute(2, 0, 1).contiguous()

    def __getitem__(self, k):
        i = self.index[k]
        b = int(round(float(self.tgts[i, 0])))
        b = max(0, min(N_BINS - 1, b))
        s = self._img(self.sonar, i)
        if self.rgb is None:
            return s, s, b
        return self._img(self.rgb, i), s, b


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, 2, 1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


class Single(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch = Branch()
        self.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(256, N_BINS))

    def forward(self, x, _):
        return self.fc(self.branch(x))


class Dual(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = Branch()
        self.sonar = Branch()
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, N_BINS))

    def forward(self, x, s):
        return self.fc(torch.cat([self.rgb(x), self.sonar(s)], dim=1))


def visible_index(tgt_path):
    t = np.load(tgt_path)
    return np.nonzero(t[:, 2] > 0.5)[0], t


@torch.no_grad()
def evaluate(model, ds, tgt, batch):
    model.eval()
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2)
    preds = []
    for x, s, _ in dl:
        preds.append(model(x.cuda(), s.cuda()).argmax(1).cpu().numpy())
    pb = np.concatenate(preds)
    gb = np.clip(np.round(tgt[:, 0]).astype(int), 0, N_BINS - 1)
    acc = float((pb == gb).mean())
    mae = float(np.abs(bin_center(pb) - bin_center(gb)).mean())
    return acc, mae, pb


def train_variant(kind, epochs, batch, lr, workers, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr_vis, tr_t = visible_index(CACHE / 'train_tgt.npy')
    counts = np.bincount(tr_t[tr_vis, 0].astype(int), minlength=N_BINS)
    w = np.sqrt(1.0 / np.maximum(counts, 1))
    w = w / w.mean()
    cw = torch.tensor(w, dtype=torch.float32, device='cuda')

    use_rgb = kind in ('rgb', 'dual')
    use_sonar = kind in ('sonar', 'dual')
    rgb_path = CACHE / 'train_img.npy' if use_rgb else None
    ds = PairDataset(rgb_path, CACHE / 'train_sonar.npy',
                     CACHE / 'train_tgt.npy', tr_vis, use_sonar)
    dl = DataLoader(ds, batch_size=batch, shuffle=True,
                    num_workers=workers, drop_last=True,
                    persistent_workers=workers > 0)

    model = {'rgb': Single, 'sonar': Single, 'dual': Dual}[kind]().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=len(dl) * epochs)

    evals = {}
    for name in ('test300', 'turn_test'):
        vis, t = visible_index(CACHE / f'{name}_tgt.npy')
        evals[name] = (PairDataset(
            CACHE / f'{name}_img.npy' if use_rgb else None,
            CACHE / f'{name}_sonar.npy',
            CACHE / f'{name}_tgt.npy', vis, use_sonar), t, vis)

    print(f'\n===== {kind} (trainable {sum(p.numel() for p in model.parameters())}) =====')
    for ep in range(epochs):
        model.train()
        tot = correct = 0
        loss_sum = 0.0
        for x, s, b in dl:
            x, s, b = x.cuda(), s.cuda(), b.cuda()
            logits = model(x, s)
            loss = F.cross_entropy(logits, b, weight=cw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(b)
            correct += (logits.argmax(1) == b).sum().item()
            tot += len(b)
        if (ep + 1) % 5 == 0 or ep == epochs - 1:
            msg = (f'{kind} ep {ep + 1:02d} loss {loss_sum / max(tot, 1):.4f} '
                   f'train_acc {correct / max(tot, 1):.3f}')
            for name, (eds, t, vis) in evals.items():
                acc, mae, _ = evaluate(model, eds, t[vis], batch)
                msg += f'  {name} {acc:.3f}/{mae:.1f}'
            print(msg, flush=True)

    print(f'--- {kind} final ---')
    for name, (eds, t, vis) in evals.items():
        acc, mae, pb = evaluate(model, eds, t[vis], batch)
        gb = np.clip(np.round(t[vis, 0]).astype(int), 0, N_BINS - 1)
        majority = np.bincount(gb, minlength=N_BINS).max() / len(gb)
        print(f'[{kind}/{name}] n={len(gb)} acc {acc:.3f} majority {majority:.3f} '
              f'MAE {mae:.1f} deg')
    return model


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
        build_sonar_cache('train', [ROOT / 'lerobot_mine_train300',
                                    ROOT / 'lerobot_mine_turn_train'])
        build_sonar_cache('test300', [ROOT / 'lerobot_mine_test300'])
        build_sonar_cache('turn_test', [ROOT / 'lerobot_mine_turn_test'])
    if args.train:
        for kind in ('rgb', 'sonar', 'dual'):
            train_variant(kind, args.epochs, args.batch, args.lr, args.workers)


if __name__ == '__main__':
    main()
