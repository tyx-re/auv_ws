#!/usr/bin/env python3
"""Save the next frame from an Image topic to a PNG.

    /home/tyx/mmdet_env/bin/python tools/save_topic_image.py \
        --topic /oag/image_result --out /tmp/result.png
"""
import argparse
import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic', default='/oag/image_result')
    parser.add_argument('--out', default='/tmp/result.png')
    args = parser.parse_args()

    rclpy.init()
    node = Node('save_topic_image')
    qos = QoSProfile(depth=5,
                     reliability=ReliabilityPolicy.RELIABLE,
                     history=HistoryPolicy.KEEP_LAST)
    saved = []

    def on_image(msg):
        if saved:
            return
        if msg.encoding in ('rgb8', 'bgr8'):
            arr = np.frombuffer(msg.data, np.uint8).reshape(
                msg.height, msg.width, 3).copy()
            if msg.encoding == 'rgb8':
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        elif msg.encoding in ('mono8', '8UC1'):
            arr = np.frombuffer(msg.data, np.uint8).reshape(
                msg.height, msg.width).copy()
        else:
            raise ValueError(f'unsupported encoding {msg.encoding}')
        cv2.imwrite(args.out, arr)
        saved.append(True)
        print(f'saved {args.out} {arr.shape}')

    node.create_subscription(Image, args.topic, on_image, qos)
    try:
        while rclpy.ok() and not saved:
            rclpy.spin_once(node, timeout_sec=0.5)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if saved else 1


if __name__ == '__main__':
    sys.exit(main())
