#!/usr/bin/env python3
"""Publish live Grounding DINO boxes on the Stonefish camera stream.

Runs the fine-tuned checkpoint in a worker thread (~0.6-0.9 s/frame) and
publishes the annotated frame on ``/gdino/annotated`` (bgr8).  View it with::

    ros2 run rqt_image_view rqt_image_view /gdino/annotated

The mmdet environment ships a headless OpenCV, so this node never opens a
local window itself.

    source /opt/ros/humble/setup.bash
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
        /home/tyx/mmdet_env/bin/python tools/gdino_viewer.py --conf 0.25
"""
import argparse
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image

TOPIC = '/stonefish_ros2/GIRONA500/d456/color/image_color'
ANNOTATED_TOPIC = '/gdino/annotated'

# One colour per class index, BGR.
COLORS = [(255, 160, 0), (0, 220, 255), (80, 255, 80),
          (0, 120, 255), (255, 80, 255), (220, 220, 0)]


def to_bgr(msg):
    arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if msg.encoding == 'rgb8' \
        else arr.copy()


def annotate(image, dets, classes):
    vis = image.copy()
    for name, score, (x1, y1, x2, y2) in dets:
        idx = classes.index(name) if name in classes else 0
        color = COLORS[idx % len(COLORS)]
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.rectangle(vis, p1, p2, color, 2)
        label = f'{name} {score:.2f}'
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        y0 = max(p1[1] - th - 8, 0)
        cv2.rectangle(vis, (p1[0], y0), (p1[0] + tw + 8, y0 + th + 8),
                      color, -1)
        cv2.putText(vis, label, (p1[0] + 4, y0 + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    return vis


class Source(Node):

    def __init__(self, topic, annotated_topic):
        super().__init__('gdino_viewer')
        self.lock = threading.Lock()
        self.frame = None
        self.seq = 0
        qos = QoSProfile(depth=1,
                         reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, topic, self.on_image, qos)
        self.pub = self.create_publisher(Image, annotated_topic, 1)
        self.annotated_topic = annotated_topic
        self.infer_ms = 0.0

    def on_image(self, msg):
        bgr = to_bgr(msg)
        with self.lock:
            self.frame = bgr
            self.seq += 1

    def latest(self):
        with self.lock:
            return self.frame, self.seq

    def publish(self, vis):
        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_color_optical_frame'
        msg.height, msg.width = vis.shape[:2]
        msg.encoding = 'bgr8'
        msg.is_bigendian = 0
        msg.step = vis.shape[1] * 3
        msg.data = vis.tobytes()
        self.pub.publish(msg)


class InferenceWorker(threading.Thread):

    def __init__(self, source, conf, classes, gdino, args):
        super().__init__(daemon=True)
        self.source = source
        self.conf = conf
        self.classes = tuple(classes)
        self.gdino = gdino
        self.args = args
        self.done_seq = -1
        self.stop_flag = threading.Event()
        self.model = None
        self.pipeline = None
        self.error = None

    def run(self):
        from gdino_live import describe, predict
        try:
            self.model = self.gdino.build_model(self.args)
            self.pipeline = self.gdino.make_pipeline()
        except Exception as exc:
            self.error = f'model load failed: {exc}'
            self.source.get_logger().error(self.error)
            return

        self.source.get_logger().info(
            f'publisher ready on {self.source.annotated_topic}')
        while not self.stop_flag.is_set():
            frame, seq = self.source.latest()
            if frame is None or seq == self.done_seq:
                time.sleep(0.02)
                continue
            self.done_seq = seq
            t0 = time.time()
            try:
                result = predict(self.model, self.pipeline, frame, self.classes)
                dets = describe(result, self.conf, self.classes)
            except Exception as exc:
                self.error = f'inference failed: {exc}'
                self.source.get_logger().error(self.error)
                continue
            ms = (time.time() - t0) * 1000.0
            vis = annotate(frame, dets, self.classes)
            self.source.publish(vis)
            self.source.infer_ms = ms
            desc = ', '.join(f'{n} {s:.2f}' for n, s, _ in dets) \
                or 'no detection'
            self.source.get_logger().info(f'{ms:.0f} ms: {desc}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default=TOPIC)
    parser.add_argument('--annotated-topic', default=ANNOTATED_TOPIC)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--classes', nargs='+', default=None,
                        help='default: the checkpoint six RGBS50 classes')
    parser.add_argument('--cfg', default=None)
    parser.add_argument('--weights', default=None)
    parser.add_argument('--bert', default=None)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()

    rclpy.init()
    source = Source(args.topic, args.annotated_topic)
    import gdino_live

    args.cfg = args.cfg or gdino_live.CFG_PATH
    args.weights = args.weights or gdino_live.CKPT
    args.bert = args.bert or gdino_live.BERT_DIR
    classes = args.classes or list(gdino_live.CLASSES)
    work = InferenceWorker(source, args.conf, classes, gdino_live, args)
    work.start()
    source.get_logger().info(
        f'detector on {args.topic}; open the annotated stream with: '
        f'ros2 run rqt_image_view rqt_image_view {args.annotated_topic}')
    try:
        rclpy.spin(source)
    except KeyboardInterrupt:
        pass
    finally:
        work.stop_flag.set()
        source.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
