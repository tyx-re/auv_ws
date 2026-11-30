#!/usr/bin/env python3
"""Run the fine-tuned Grounding DINO (R50) on live Stonefish camera frames.

The checkpoint is the user's own fine-tune from
/home/tyx/projects/mm_grounding_dino_underwater.  The full training config is
embedded in the checkpoint; ``tools/gdino_r50_finetune_cfg.py`` is that config
extracted verbatim.  Its BERT name is overridden to the local tokenizer copy
because the training machine's paths do not exist here.

    source /opt/ros/humble/setup.bash
    /home/tyx/mmdet_env/bin/python tools/gdino_live.py --count 3

Offline check on a single image:

    /home/tyx/mmdet_env/bin/python tools/gdino_live.py \
        --image /tmp/now_cam.png --out /tmp
"""
import argparse
import os
import time

import cv2
import numpy as np
import torch
from mmcv.transforms import Compose
from mmengine.config import Config
from mmdet.apis import init_detector

CLASSES = ('connected_polyhedron', 'fake_person', 'frustum',
           'iron_ball', 'octahedron', 'uuv')
BERT_DIR = '/home/tyx/projects/mm_grounding_dino_underwater/bert-base-uncased'
CFG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        'gdino_r50_finetune_cfg.py')
CKPT = '/home/tyx/下载/grounding-dino_r50_finetune_17e_best_20260530.pth'
TOPIC = '/stonefish_ros2/GIRONA500/d456/color/image_color'


def allow_checkpoint_globals():
    """Allowlist the metadata types inside the user's own checkpoint.

    mmengine loads with torch.load(weights_only=True) in torch >= 2.6; the
    checkpoint carries mmengine/numpy metadata next to the tensors, so those
    types have to be declared safe before init_detector unpickles it.
    """
    import inspect
    import torch
    import numpy.core.multiarray as _ma
    from mmengine.logging.history_buffer import HistoryBuffer

    globals_ = [HistoryBuffer, _ma._reconstruct, _ma.scalar,
                np.ndarray, np.dtype, getattr]
    try:
        import numpy._core.multiarray as _ma2
        globals_ += [_ma2._reconstruct, _ma2.scalar]
    except Exception:
        pass
    import numpy.dtypes as ndt
    globals_ += [c for _, c in inspect.getmembers(ndt, inspect.isclass)]
    torch.serialization.add_safe_globals(globals_)


def build_model(args):
    allow_checkpoint_globals()
    cfg = Config.fromfile(args.cfg)
    cfg.model.language_model.name = args.bert
    model = init_detector(cfg, args.weights, device=args.device)
    return model


def make_pipeline():
    """Test pipeline without the config's annotations/meta_keys.

    The config's evaluation pipeline lists ``text`` in ``meta_keys`` *and*
    PackDetInputs assigns it as a field, which collides on unlabelled camera
    frames, so build the inference pipeline here instead.
    """
    return Compose([
        dict(type='mmdet.LoadImageFromNDArray'),
        dict(type='mmdet.FixScaleResize', scale=(800, 1333),
             keep_ratio=True, backend='pillow'),
        dict(type='mmdet.PackDetInputs',
             meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                        'scale_factor')),
    ])


def predict(model, pipeline, bgr, classes):
    data = dict(img=bgr, img_id=0, text=tuple(classes), custom_entities=False)
    data = pipeline(data)
    data_ = dict(inputs=[data['inputs']], data_samples=[data['data_samples']])
    with torch.no_grad():
        return model.test_step(data_)[0]


def describe(result, score_thr, classes=CLASSES):
    boxes = result.pred_instances
    labels = boxes.labels.cpu().numpy() if hasattr(boxes, 'labels') else []
    scores = boxes.scores.cpu().numpy() if hasattr(boxes, 'scores') else []
    bboxes = boxes.bboxes.cpu().numpy() if hasattr(boxes, 'bboxes') else []
    out = []
    for label, score, box in zip(labels, scores, bboxes):
        if float(score) < score_thr:
            continue
        name = classes[int(label)] if int(label) < len(classes) else str(label)
        out.append((name, float(score), [float(v) for v in box]))
    return out


def annotate(image, dets):
    vis = image.copy()
    for name, score, (x1, y1, x2, y2) in dets:
        p1 = (int(x1), int(y1))
        p2 = (int(x2), int(y2))
        cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
        cv2.putText(vis, f'{name} {score:.2f}', (p1[0], max(p1[1] - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return vis


def run_live(model, pipeline, args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import (HistoryPolicy, QoSProfile, ReliabilityPolicy)
    from sensor_msgs.msg import Image

    class Capture(Node):

        def __init__(self):
            super().__init__('gdino_capture')
            self.saved = 0
            self.last = 0.0
            os.makedirs(args.out, exist_ok=True)
            qos = QoSProfile(depth=2,
                             reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST)
            self.create_subscription(Image, args.topic, self.on_image, qos)

        def on_image(self, msg):
            if self.saved >= args.count:
                return
            now = time.time()
            if now - self.last < args.interval:
                return
            self.last = now

            arr = np.frombuffer(msg.data, np.uint8).reshape(
                msg.height, msg.width, 3)
            bgr = (cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                   if msg.encoding == 'rgb8' else arr.copy())

            t0 = time.time()
            result = predict(model, pipeline, bgr, args.classes)
            dets = describe(result, args.conf, args.classes)
            dt = (time.time() - t0) * 1000

            vis = annotate(bgr, dets)
            idx = self.saved + 1
            path = os.path.join(args.out, f'gdino_{idx:02d}.jpg')
            cv2.imwrite(path, vis)
            self.saved += 1

            desc = (', '.join(f'{n} {s:.2f}' for n, s, _ in dets)
                    or 'no detection')
            print(f'[{idx}/{args.count}] {os.path.basename(path)} '
                  f'({dt:.0f} ms): {desc}', flush=True)

    rclpy.init()
    node = Capture()
    try:
        while rclpy.ok() and node.saved < args.count:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    print(f'saved {node.saved} images to {args.out}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default=CFG_PATH)
    parser.add_argument('--weights', default=CKPT)
    parser.add_argument('--bert', default=BERT_DIR)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--image', default=None,
                        help='run once on an image instead of the camera')
    parser.add_argument('--topic', default=TOPIC)
    parser.add_argument('--out', default='/home/tyx/ros2_ws/gdino_results')
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--interval', type=float, default=2.0)
    parser.add_argument('--conf', type=float, default=0.3)
    parser.add_argument('--classes', nargs='+', default=list(CLASSES))
    args = parser.parse_args()

    model = build_model(args)
    pipeline = make_pipeline()

    if args.image:
        img = cv2.imread(args.image)
        result = predict(model, pipeline, img, args.classes)
        dets = describe(result, args.conf, args.classes)
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, 'gdino_single.jpg')
        cv2.imwrite(path, annotate(img, dets))
        print('detections:', [(n, round(s, 2)) for n, s, _ in dets])
        print('saved', path)
        return

    run_live(model, pipeline, args)


if __name__ == '__main__':
    main()
