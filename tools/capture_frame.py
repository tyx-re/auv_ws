#!/usr/bin/env python3
"""Save a few raw frames from the Stonefish camera.

    python3 tools/capture_frame.py --out /tmp/hold_cam.png --count 1
"""
import argparse

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class Capture(Node):

    def __init__(self, args):
        super().__init__('capture_frame')
        self.args = args
        self.saved = 0
        qos = QoSProfile(depth=2,
                         reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Image, args.topic, self.on_image, qos)

    def on_image(self, msg):
        arr = np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.width, 3)
        bgr = (cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
               if msg.encoding == 'rgb8' else arr.copy())
        path = self.args.out
        if self.args.count > 1:
            path = path.rsplit('.', 1)[0] + f'_{self.saved + 1:02d}.png'
        cv2.imwrite(path, bgr)
        self.saved += 1
        print(f'saved {path}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--topic',
        default='/stonefish_ros2/GIRONA500/d456/color/image_color')
    parser.add_argument('--out', default='/tmp/hold_cam.png')
    parser.add_argument('--count', type=int, default=1)
    args = parser.parse_args()

    rclpy.init()
    node = Capture(args)
    try:
        while rclpy.ok() and node.saved < args.count:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
