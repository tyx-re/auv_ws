#!/usr/bin/env python3
"""Load the trained RGB-sonar OAG checkpoint and run one inference.

Usage:
    oag_smoke.py --image demo.jpg [--sonar sonar.png] [--device cuda:0]

The sonar image is optional; when omitted a synthetic grayscale frame is used
so the forward pass can still be exercised before the simulator is running.
"""
import argparse
import inspect
import math
import os
import sys

REPO = '/home/tyx/projects/mm_grounding_dino_underwater'
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402
from mmengine.utils import import_modules_from_strings  # noqa: E402
from mmdet.registry import MODELS  # noqa: E402
from mmdet.structures import DetDataSample  # noqa: E402

DEFAULT_CFG = os.path.join(
    REPO, 'configs/underwater_grounding_dino/oag_train/'
    'oag_double_resnet50_single_fusion_rgbs20_finetune_12e.py')
DEFAULT_CKPT = '/home/tyx/下载/epoch_12.pth'
DEFAULT_BERT = os.path.join(REPO, 'bert-base-uncased')

CLASSES = ('fish', 'fishing_net', 'mine', 'stick')
PROMPT = 'fish. fishing net. mine. stick.'
# Character spans of each class in PROMPT; supplying them skips spaCy NER.
TOKENS_POSITIVE = [[(0, 4)], [(6, 17)], [(19, 23)], [(25, 30)]]
PALETTE = [(255, 60, 60), (60, 200, 60), (60, 60, 255), (240, 200, 60)]


def _allow_metadata_types():
    """Allowlist the metadata objects mmengine stores next to the tensors."""
    import numpy.core.multiarray as _ma
    from mmengine.logging.history_buffer import HistoryBuffer
    allowed = [HistoryBuffer, _ma._reconstruct, _ma.scalar, np.ndarray,
               np.dtype, getattr]
    try:
        import numpy._core.multiarray as _ma2
        allowed += [_ma2._reconstruct, _ma2.scalar]
    except Exception:
        pass
    import numpy.dtypes as ndt
    allowed += [c for _, c in inspect.getmembers(ndt, inspect.isclass)]
    torch.serialization.add_safe_globals(allowed)


def _load_checkpoint(ckpt_path):
    """Load with weights_only=True; downloaded checkpoints are untrusted."""
    _allow_metadata_types()
    return torch.load(ckpt_path, map_location='cpu', weights_only=True)


def build_model(cfg_path, ckpt_path, bert_dir, device):
    cfg = Config.fromfile(cfg_path)
    cfg.model.language_model.name = bert_dir
    # The checkpoints below were used for ImageNet init; our state dict
    # already carries every weight, so skip fetching them.
    for key in ('backbone', 'sonar_backbone'):
        cfg.model[key].pop('init_cfg', None)
    cfg.model.pop('load_from', None)

    if cfg.get('custom_imports'):
        import_modules_from_strings(**cfg['custom_imports'])
    init_default_scope('mmdet')

    model = MODELS.build(cfg.model)
    model.cfg = cfg

    ckpt = _load_checkpoint(ckpt_path)
    state_dict = ckpt.get('state_dict', ckpt)
    state_dict = {
        (k[7:] if k.startswith('module.') else k): v
        for k, v in state_dict.items()
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f'[load] {len(missing)} missing keys, e.g. {missing[:5]}')
    if unexpected:
        print(f'[load] {len(unexpected)} unexpected keys, '
              f'e.g. {unexpected[:5]}')
    if not missing and not unexpected:
        print(f'[load] all {len(state_dict)} tensors matched exactly')

    model.to(device)
    model.eval()
    return model, cfg


def resize_rgb(bgr, max_short=800, max_long=1333):
    """mmcv imrescale(keep_ratio) equivalent of the test pipeline."""
    h, w = bgr.shape[:2]
    scale = min(max_short / min(h, w), max_long / max(h, w))
    new_w, new_h = int(w * scale + 0.5), int(h * scale + 0.5)
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)


# FLS geometry from auv_hybrid.scn: 256 beams x 500 bins, 150 deg horizontal
# FOV.  The raw frame is range-azimuth: columns are beams across the FOV, rows
# are range bins with the minimum range on the bottom row.
FLS_HFOV_DEG = 150.0


def polar_to_fan(sonar, h_fov_deg=FLS_HFOV_DEG):
    """Render the range-azimuth FLS frame as the sector a sonar display shows.

    Near range stays at the apex (bottom centre), far range lands on the
    outer arc, so the result has the fan shape of a real FLS screen instead
    of a rectangular range-azimuth raster.  Pixels outside the sector are 0.
    """
    bins, beams = sonar.shape
    height = bins
    half = math.radians(h_fov_deg) / 2.0
    width = int(round(2.0 * math.sin(half) * height))
    cx = (width - 1) / 2.0
    cy = height - 1.0
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    dx = xs - cx
    dy = cy - ys
    radius = np.hypot(dx, dy) / (height - 1.0)
    theta = np.arctan2(dx, dy)
    inside = (radius <= 1.0) & (np.abs(theta) <= half)
    map_x = ((theta + half) / (2.0 * half) * (beams - 1)).astype(np.float32)
    map_y = ((1.0 - radius) * (bins - 1)).astype(np.float32)
    fan = cv2.remap(sonar, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    fan[~inside] = 0
    return fan


def synthetic_sonar(size=1000, seed=0):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    for _ in range(6):
        cy, cx = rng.integers(100, size - 100, 2)
        r = rng.integers(30, 120)
        blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r ** 2))
        img = np.maximum(img, (blob * rng.uniform(120, 255)).astype(np.uint8))
    return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', default=os.path.join(REPO, 'demo/demo.jpg'))
    parser.add_argument('--sonar', default=None)
    parser.add_argument('--sonar-mode', choices=('polar', 'fan'), default='polar',
                        help='feed the raw range-azimuth frame (polar) or the '
                             'rendered sector image (fan)')
    parser.add_argument('--cfg', default=DEFAULT_CFG)
    parser.add_argument('--ckpt', default=DEFAULT_CKPT)
    parser.add_argument('--bert', default=DEFAULT_BERT)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--score-thr', type=float, default=0.3)
    parser.add_argument('--out', default='/tmp/oag_smoke.jpg')
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise SystemExit(f'cannot read {args.image}')
    ori_h, ori_w = bgr.shape[:2]

    if args.sonar:
        sonar = cv2.imread(args.sonar, cv2.IMREAD_GRAYSCALE)
        if sonar is None:
            raise SystemExit(f'cannot read {args.sonar}')
    else:
        sonar = synthetic_sonar()
        print('[warn] no --sonar given, using a synthetic frame')

    if args.sonar_mode == 'fan' and args.sonar:
        sonar = polar_to_fan(sonar)
        cv2.imwrite(os.path.splitext(args.out)[0] + '_sonar_fan.png', sonar)

    model, _ = build_model(args.cfg, args.ckpt, args.bert, args.device)

    resized = resize_rgb(bgr)
    h, w = resized.shape[:2]
    w_scale, h_scale = w / ori_w, h / ori_h

    data_sample = DetDataSample(
        metainfo=dict(
            img_id=0,
            img_path=args.image,
            ori_shape=(ori_h, ori_w),
            img_shape=(h, w),
            pad_shape=(h, w),
            scale_factor=(w_scale, h_scale),
        ))
    data_sample.text = PROMPT
    data_sample.tokens_positive = TOKENS_POSITIVE
    data_sample.sonar_img = torch.from_numpy(sonar)

    data = dict(
        inputs=[torch.from_numpy(resized).permute(2, 0, 1).contiguous()],
        data_samples=[data_sample],
    )
    data = model.data_preprocessor(data, False)
    with torch.no_grad():
        results = model(**data, mode='predict')

    pred = results[0].pred_instances
    keep = pred.scores > args.score_thr
    bboxes = pred.bboxes[keep].cpu().numpy()
    scores = pred.scores[keep].cpu().numpy()
    labels = pred.labels[keep].cpu().numpy()
    print(f'[results] {int(keep.sum())} detections above {args.score_thr}')
    vis = bgr.copy()
    for box, score, label in zip(bboxes, scores, labels):
        name = CLASSES[label] if label < len(CLASSES) else str(label)
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        color = PALETTE[label % len(PALETTE)]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, f'{name} {score:.2f}', (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        print(f'  {name:12s} {score:.3f}  [{x1}, {y1}, {x2}, {y2}]')
    cv2.imwrite(args.out, vis)
    print(f'[done] visualization -> {args.out}')


if __name__ == '__main__':
    main()
