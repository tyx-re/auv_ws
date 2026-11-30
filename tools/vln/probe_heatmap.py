#!/usr/bin/env python3
"""RGB heatmap probe: localise the target pixel, derive the heading.

Instead of 12-way classification over pooled features, the CNN predicts a
spatial heatmap at 60x80 (2x downsampled from the 160x120 cache).  Training
uses a soft Gaussian target and a spatial softmax, so the loss is a soft
cross-entropy over cells; inference uses the expected cell (soft-argmax) and
converts the pixel to a bearing through the D456 intrinsics.

Pixel labels come from make_uv_labels.py:
    [u640, v640, distance, visible, heading_bin]

    python probe_heatmap.py --epochs 30
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CACHE = Path('/root/gpufree-data/probe_cache')
W, H = 160, 120
HM_W, HM_H = 80, 60
N_BINS = 12
BIN_W = 7.5
HALF = 45.0


def bin_center(b):
    return -HALF + BIN_W * b


def heading_to_bin(h):
    return int(max(0, min(N_BINS - 1,
                          round((h + HALF) / BIN_W))))


class HeatDataset(Dataset):
    def __init__(self, img_path, uv_path, index):
        self.imgs = np.load(img_path, mmap_mode='r')
        self.uv = np.load(uv_path)
        self.index = index
        assert len(self.imgs) == len(self.uv), (img_path, len(self.imgs), len(self.uv))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i = self.index[k]
        img = self.imgs[i].astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        x = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        uv = self.uv[i]
        # cache pixel -> heatmap cell
        u = float(uv[0]) / 8.0          # 640 px -> 80 cells
        v = float(uv[1]) / (400.0 / 60.0)   # 400 px -> 60 cells
        return x, torch.tensor([u, v], dtype=torch.float32), \
            torch.tensor(float(uv[2]), dtype=torch.float32)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, 2, 1, bias=False),
                nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.deconv = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.head = nn.Conv2d(128, 1, 1)
        self.dist = nn.Linear(256, 1)

    def forward(self, x):
        f = self.features(x)                    # B,256,8,10
        h = F.interpolate(f, size=(HM_H, HM_W), mode='bilinear',
                          align_corners=False)
        h = self.head(self.deconv(h)).flatten(1)   # B,4800
        d = self.dist(F.adaptive_avg_pool2d(f, 1).flatten(1)).squeeze(1)
        return h, d


def gaussian_target(uv, sigma=2.5):
    """uv: (B,2) in heatmap cells -> (B, HM_H*HM_W) normalised Gaussian."""
    gy, gx = torch.meshgrid(
        torch.arange(HM_H, device=uv.device, dtype=uv.dtype),
        torch.arange(HM_W, device=uv.device, dtype=uv.dtype),
        indexing='ij')
    d2 = (gx[None] - uv[:, 0, None, None]) ** 2 + \
         (gy[None] - uv[:, 1, None, None]) ** 2
    t = torch.exp(-d2 / (2 * sigma ** 2)).reshape(uv.shape[0], -1)
    return t / t.sum(dim=1, keepdim=True)


def decode(logits):
    prob = F.softmax(logits, dim=1)
    gy, gx = torch.meshgrid(
        torch.arange(HM_H, device=logits.device, dtype=logits.dtype),
        torch.arange(HM_W, device=logits.device, dtype=logits.dtype),
        indexing='ij')
    u = (prob * gx.flatten()[None]).sum(1)
    v = (prob * gy.flatten()[None]).sum(1)
    return u, v


@torch.no_grad()
def evaluate(model, ds, batch):
    model.eval()
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2)
    pu, pv, pd = [], [], []
    for x, uv, dist in dl:
        logits, d = model(x.cuda())
        u, v = decode(logits)
        pu.append(u.cpu())
        pv.append(v.cpu())
        pd.append(d.cpu())
    pu = torch.cat(pu).numpy()
    pv = torch.cat(pv).numpy()
    pd = torch.cat(pd).numpy()
    # heatmap cell -> 640x400 pixel -> bearing
    u640 = pu * 8.0
    bearing = np.degrees(np.arctan((u640 - 320.0) / 320.0))
    return bearing, pv * (400.0 / 60.0), pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--dist-weight', type=float, default=0.1)
    args = ap.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    tr_uv = np.load(CACHE / 'train_uv.npy')
    tr_idx = np.nonzero(tr_uv[:, 3] > 0.5)[0]
    ds = HeatDataset(CACHE / 'train_img.npy', CACHE / 'train_uv.npy', tr_idx)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, drop_last=True,
                    persistent_workers=args.workers > 0)

    model = Net().cuda()
    print('trainable', sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=len(dl) * args.epochs)

    evals = {}
    for name in ('test300', 'turn_test'):
        uv = np.load(CACHE / f'{name}_uv.npy')
        idx = np.nonzero(uv[:, 3] > 0.5)[0]
        evals[name] = (HeatDataset(CACHE / f'{name}_img.npy',
                                   CACHE / f'{name}_uv.npy', idx), uv[idx])

    for ep in range(args.epochs):
        model.train()
        tot = 0
        loss_sum = 0.0
        for x, uv, dist in dl:
            x, uv, dist = x.cuda(), uv.cuda(), dist.cuda()
            logits, d = model(x)
            target = gaussian_target(uv)
            loss_hm = -(target * F.log_softmax(logits, dim=1)).sum(1).mean()
            loss_d = F.mse_loss(d, dist)
            loss = loss_hm + args.dist_weight * loss_d
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(x)
            tot += len(x)
        if (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            msg = f'ep {ep + 1:02d} loss {loss_sum / max(tot, 1):.4f}'
            for name, (eds, uv_gt) in evals.items():
                bearing, v_px, d_pred = evaluate(model, eds, args.batch)
                b = np.clip(np.round(uv_gt[:, 4]).astype(int), 0, N_BINS - 1)
                err = np.abs(bearing - np.array([bin_center(x) for x in b]))
                pb = np.array([heading_to_bin(h) for h in bearing])
                msg += (f'  {name} acc {(pb == b).mean():.3f} '
                        f'mae {err.mean():.1f} dRMSE '
                        f'{np.sqrt(((d_pred - uv_gt[:, 2]) ** 2).mean()):.2f}')
            print(msg, flush=True)

    print('\n===== final =====')
    for name, (eds, uv_gt) in evals.items():
        bearing, v_px, d_pred = evaluate(model, eds, args.batch)
        b = np.clip(np.round(uv_gt[:, 4]).astype(int), 0, N_BINS - 1)
        err = np.abs(bearing - np.array([bin_center(x) for x in b]))
        pb = np.array([heading_to_bin(h) for h in bearing])
        majority = np.bincount(b, minlength=N_BINS).max() / len(b)
        u_pred = 320.0 + 320.0 * np.tan(np.radians(bearing))
        pix_err = np.median(np.abs(u_pred - uv_gt[:, 0]))
        print(f'[{name}] n={len(b)} acc {(pb == b).mean():.3f} '
              f'majority {majority:.3f} MAE {err.mean():.1f} deg  '
              f'dist RMSE {np.sqrt(((d_pred - uv_gt[:, 2]) ** 2).mean()):.2f} m  '
              f'median u error {pix_err:.0f}px (640 wide)')
        for bb in range(N_BINS):
            mb = b == bb
            if mb.sum():
                print(f'  bin {bb:2d}: n={mb.sum():4d} '
                      f'recall={(pb[mb] == bb).mean():.3f}')
    torch.save(model.state_dict(),
               '/root/gpufree-data/models/probe_heatmap.pt')
    print('saved /root/gpufree-data/models/probe_heatmap.pt')


if __name__ == '__main__':
    main()
