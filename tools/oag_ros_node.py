#!/usr/bin/env python3
"""Run the trained RGB-sonar OAG detector on live Stonefish imagery.

Subscribes to the simulated RGB camera and a forward-looking sonar, runs the
OAG model on the newest synchronised pair, and publishes detections plus an
annotated image.

Run it from a shell that already sourced ROS 2 Humble, using the conda env that
holds torch/mmdet:

    source /opt/ros/humble/setup.bash
    /home/tyx/mmdet_env/bin/python tools/oag_ros_node.py \
        --rgb-topic /stonefish_ros2/GIRONA500/d456/color/image_color \
        --sonar-topic /stonefish_ros2/GIRONA500/fls/image
"""
import argparse
import os
import sys
import threading
import time

REPO = '/home/tyx/projects/mm_grounding_dino_underwater'
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmdet.structures import DetDataSample  # noqa: E402

import rclpy  # noqa: E402
from message_filters import ApproximateTimeSynchronizer, Subscriber  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from std_msgs.msg import Header  # noqa: E402
from vision_msgs.msg import (BoundingBox2D, Detection2D,  # noqa: E402
                             Detection2DArray, ObjectHypothesisWithPose)

from oag_smoke import (CLASSES, PALETTE, PROMPT, TOKENS_POSITIVE,  # noqa: E402
                       build_model, polar_to_fan, resize_rgb)


def image_to_array(msg):
    """sensor_msgs/Image -> numpy without cv_bridge."""
    if msg.encoding in ('rgb8', 'bgr8'):
        arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        return arr.copy()
    if msg.encoding in ('mono8', '8UC1'):
        return np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width).copy()
    raise ValueError(f'unsupported encoding {msg.encoding}')


class OAGNode(Node):
    def __init__(self, args):
        super().__init__('oag_inference')
        self.args = args
        t0 = time.time()
        self.model, _ = build_model(args.cfg, args.ckpt, args.bert, args.device)
        self.get_logger().info(f'model ready in {time.time() - t0:.1f}s')

        qos = QoSProfile(depth=5,
                         reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.pub_dets = self.create_publisher(Detection2DArray, args.dets_topic, 10)
        self.pub_img = self.create_publisher(Image, args.image_topic, qos)
        self.pub_sonar = self.create_publisher(Image, args.sonar_out_topic, qos)

        rgb_sub = Subscriber(self, Image, args.rgb_topic, qos_profile=qos)
        sonar_sub = Subscriber(self, Image, args.sonar_topic, qos_profile=qos)
        self.sync = ApproximateTimeSynchronizer(
            [rgb_sub, sonar_sub], queue_size=10, slop=args.slop)
        self.sync.registerCallback(self.on_pair)

        self._lock = threading.Lock()
        self._pair = None
        self._event = threading.Event()
        self._running = True
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()
        self.get_logger().info(
            f'rgb={args.rgb_topic} sonar={args.sonar_topic} '
            f'mode={args.sonar_mode} device={args.device}')

    def on_pair(self, rgb_msg, sonar_msg):
        with self._lock:
            self._pair = (rgb_msg, sonar_msg)
        self._event.set()

    def _loop(self):
        while self._running and rclpy.ok():
            if not self._event.wait(timeout=0.5):
                continue
            self._event.clear()
            with self._lock:
                pair = self._pair
            if pair is None:
                continue
            try:
                self.process(*pair)
            except Exception as exc:  # keep the node alive for debugging
                self.get_logger().error(f'inference failed: {exc!r}')

    def process(self, rgb_msg, sonar_msg):
        t0 = time.time()
        frame = image_to_array(rgb_msg)
        if rgb_msg.encoding == 'rgb8':
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            bgr = frame
        sonar = image_to_array(sonar_msg)
        if sonar.ndim == 3:
            sonar = cv2.cvtColor(sonar, cv2.COLOR_BGR2GRAY)
        if self.args.rotate_sonar:
            sonar = np.rot90(sonar)
        if self.args.sonar_mode == 'fan':
            sonar = polar_to_fan(sonar)

        ori_h, ori_w = bgr.shape[:2]
        resized = resize_rgb(bgr)
        h, w = resized.shape[:2]
        sample = DetDataSample(
            metainfo=dict(
                img_id=0,
                img_path='sim',
                ori_shape=(ori_h, ori_w),
                img_shape=(h, w),
                pad_shape=(h, w),
                scale_factor=(w / ori_w, h / ori_h),
            ))
        sample.text = PROMPT
        sample.tokens_positive = TOKENS_POSITIVE
        sample.sonar_img = torch.from_numpy(sonar)

        data = dict(
            inputs=[torch.from_numpy(resized).permute(2, 0, 1).contiguous()],
            data_samples=[sample],
        )
        data = self.model.data_preprocessor(data, False)
        with torch.no_grad():
            results = self.model(**data, mode='predict')
        pred = results[0].pred_instances
        keep = pred.scores > self.args.score_thr
        bboxes = pred.bboxes[keep].cpu().numpy()
        scores = pred.scores[keep].cpu().numpy()
        labels = pred.labels[keep].cpu().numpy()

        self.publish(rgb_msg.header, bgr, sonar, bboxes, scores, labels)
        latency = (time.time() - t0) * 1000
        self.get_logger().info(
            f'{len(bboxes)} det, infer {latency:.0f} ms',
            throttle_duration_sec=1.0)

    def publish(self, header, bgr, sonar, bboxes, scores, labels):
        dets = Detection2DArray()
        dets.header = Header(stamp=header.stamp, frame_id=header.frame_id)
        vis = bgr.copy()
        for box, score, label in zip(bboxes, scores, labels):
            name = CLASSES[label] if label < len(CLASSES) else str(label)
            x1, y1, x2, y2 = (float(v) for v in box)
            det = Detection2D()
            det.header = dets.header
            det.bbox = BoundingBox2D()
            det.bbox.center.position.x = (x1 + x2) / 2
            det.bbox.center.position.y = (y1 + y2) / 2
            det.bbox.center.theta = 0.0
            det.bbox.size_x = x2 - x1
            det.bbox.size_y = y2 - y1
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = name
            hyp.hypothesis.score = float(score)
            det.results.append(hyp)
            dets.detections.append(det)

            color = PALETTE[label % len(PALETTE)]
            a, b, c, d = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
            cv2.rectangle(vis, (a, b), (c, d), color, 2)
            cv2.putText(vis, f'{name} {score:.2f}', (a, max(b - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        self.pub_dets.publish(dets)

        out = Image()
        out.header = dets.header
        out.height, out.width = vis.shape[:2]
        out.encoding = 'bgr8'
        out.is_bigendian = 0
        out.step = out.width * 3
        out.data = vis.tobytes()
        self.pub_img.publish(out)

        # Exactly the sonar image the model saw (polar or fan), so the viewer
        # can show both modalities side by side.
        sonar_msg = Image()
        sonar_msg.header = dets.header
        sonar_msg.height, sonar_msg.width = sonar.shape[:2]
        sonar_msg.encoding = 'mono8'
        sonar_msg.is_bigendian = 0
        sonar_msg.step = sonar_msg.width
        sonar_msg.data = np.ascontiguousarray(sonar).tobytes()
        self.pub_sonar.publish(sonar_msg)

    def shutdown(self):
        self._running = False
        self._event.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rgb-topic', default='/stonefish_ros2/GIRONA500/d456/color/image_color')
    parser.add_argument('--sonar-topic',
                        default='/stonefish_ros2/GIRONA500/fls/image')
    parser.add_argument('--dets-topic', default='/oag/detections')
    parser.add_argument('--image-topic', default='/oag/image_result')
    parser.add_argument('--sonar-out-topic', default='/oag/sonar_input')
    parser.add_argument('--sonar-mode', choices=('polar', 'fan'), default='fan',
                        help='raw range-azimuth frame (polar) or rendered '
                             'sector image (fan)')
    parser.add_argument('--slop', type=float, default=0.5)
    parser.add_argument('--score-thr', type=float, default=0.3)
    parser.add_argument('--rotate-sonar', action='store_true',
                        help='rotate the sonar frame before inference')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--cfg', default=os.path.join(
        REPO, 'configs/underwater_grounding_dino/oag_train/'
        'oag_double_resnet50_single_fusion_rgbs20_finetune_12e.py'))
    parser.add_argument('--ckpt', default='/home/tyx/下载/epoch_12.pth')
    parser.add_argument('--bert', default=os.path.join(REPO, 'bert-base-uncased'))
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = OAGNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
