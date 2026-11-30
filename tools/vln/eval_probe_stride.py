#!/usr/bin/env python3
"""Evaluate the saved pure-image heatmap probe on the VLM's stride-10 frames."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from probe_heatmap import Net, decode, bin_center, heading_to_bin, HM_H, HM_W

CACHE = Path('/root/gpufree-data/probe_cache')
DATASETS = {
    'test300': ('/root/gpufree-data/vln_dataset/lerobot_heatmap_test300', 'test300_uv.npy'),
    'turn_test': ('/root/gpufree-data/vln_dataset/lerobot_heatmap_turn_test', 'turn_test_uv.npy'),
}


class ImgDS(Dataset):
    def __init__(self, imgs, idx):
        self.imgs = imgs
        self.idx = idx

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        x = self.imgs[i].astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5
        return torch.from_numpy(x).permute(2, 0, 1).contiguous()


def main():
    model = Net().cuda()
    model.load_state_dict(torch.load('/root/gpufree-data/models/probe_heatmap.pt',
                                     map_location='cpu'))
    model.eval()
    for name, (ds_path, uv_name) in DATASETS.items():
        uv = np.load(CACHE / uv_name)
        episodes = [json.loads(l) for l in
                    (Path(ds_path) / 'meta/episodes.jsonl').read_text().splitlines()
                    if l]
        offs = np.cumsum([0] + [e['length'] for e in episodes[:-1]])
        idx = []
        for off, e in zip(offs, episodes):
            idx.extend(range(off, off + e['length'], 10))
        idx = np.array(idx)
        idx = idx[uv[idx, 3] > 0.5]
        imgs = np.load(CACHE / f'{name}_img.npy', mmap_mode='r')
        dl = DataLoader(ImgDS(imgs, idx), batch_size=128, shuffle=False,
                        num_workers=2)
        pu, pv = [], []
        with torch.no_grad():
            for x in dl:
                logits, _ = model(x.cuda())
                u, v = decode(logits)
                pu.append(u.cpu())
                pv.append(v.cpu())
        u = torch.cat(pu).numpy() * 8.0
        bearing = np.degrees(np.arctan((u - 320.0) / 320.0))
        gb = np.clip(np.round(uv[idx, 4]).astype(int), 0, 11)
        pb = np.array([heading_to_bin(h) for h in bearing])
        err = np.abs(bearing - np.array([bin_center(b) for b in gb]))
        majority = np.bincount(gb, minlength=12).max() / len(gb)
        print(f'[{name}] n={len(gb)} acc {(pb == gb).mean():.3f} '
              f'majority {majority:.3f} MAE {err.mean():.1f} deg')


if __name__ == '__main__':
    main()
