#!/usr/bin/env python3
"""Capture N live camera frames, run YOLO and save annotated images.

Run with the venv that has ultralytics (system python does not):

    source /opt/ros/humble/setup.bash
    /home/tyx/yolo_env/bin/python tools/yolo_save.py \
        --count 5 --interval 1.5 --out ~/ros2_ws/yolo_results
"""
import argparse
import os
import time

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from ultralytics import YOLO


class YoloCapture(Node):

    def __init__(self, args):
        super().__init__('yolo_capture')
        self.args = args
        self.model = YOLO(args.model)
        self.saved = 0
        self.last = 0.0
        os.makedirs(args.out, exist_ok=True)
        qos = QoSProfile(depth=2,
                         reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, args.topic, self.on_image, qos)

    def on_image(self, msg):
        if self.saved >= self.args.count:
            return
        now = time.time()
        if now - self.last < self.args.interval:
            return
        self.last = now

        arr = np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.width, 3)
        bgr = (cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
               if msg.encoding == 'rgb8' else arr.copy())

        result = self.model(bgr, conf=self.args.conf, verbose=False)[0]
        vis = result.plot()
        idx = self.saved + 1
        path = os.path.join(self.args.out, f'yolo_{idx:02d}.jpg')
        cv2.imwrite(path, vis)
        self.saved += 1

        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            desc = 'no detection'
        else:
            desc = ', '.join(
                f'{self.model.names[int(c)]} {float(s):.2f}'
                for c, s in zip(boxes.cls, boxes.conf))
        print(f'[{idx}/{self.args.count}] {os.path.basename(path)}: {desc}',
              flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='/home/tyx/下载/best.pt')
    parser.add_argument('--topic',
                        default='/stonefish_ros2/GIRONA500/d456/color/image_color')
    parser.add_argument('--out', default='/home/tyx/ros2_ws/yolo_results')
    parser.add_argument('--count', type=int, default=5)
    parser.add_argument('--interval', type=float, default=1.5)
    parser.add_argument('--conf', type=float, default=0.35)
    args = parser.parse_args()

    rclpy.init()
    node = YoloCapture(args)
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


if __name__ == '__main__':
    main()
