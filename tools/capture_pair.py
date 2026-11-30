#!/usr/bin/env python3
"""Save one synchronised RGB + sonar pair from the running simulation.

    /home/tyx/mmdet_env/bin/python tools/capture_pair.py --out /tmp/pair

Writes ``rgb.png`` and ``sonar.png``.  Both topics must use RELIABLE QoS
(Stonefish's sonar publisher does).
"""
import argparse
import sys

import cv2
import numpy as np
import rclpy
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def to_array(msg):
    if msg.encoding in ('rgb8', 'bgr8'):
        return np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.width, 3).copy()
    if msg.encoding in ('mono8', '8UC1'):
        return np.frombuffer(msg.data, np.uint8).reshape(
            msg.height, msg.width).copy()
    raise ValueError(f'unsupported encoding {msg.encoding}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rgb-topic',
                        default='/stonefish_ros2/GIRONA500/d456/color/image_color')
    parser.add_argument('--sonar-topic',
                        default='/stonefish_ros2/GIRONA500/fls/image')
    parser.add_argument('--slop', type=float, default=0.5)
    parser.add_argument('--out', default='/tmp/pair')
    args = parser.parse_args()

    rclpy.init()
    node = Node('capture_pair')
    qos = QoSProfile(depth=5,
                     reliability=ReliabilityPolicy.RELIABLE,
                     history=HistoryPolicy.KEEP_LAST)

    saved = []

    def on_pair(rgb_msg, sonar_msg):
        if saved:
            return
        rgb = to_array(rgb_msg)
        if rgb_msg.encoding == 'rgb8':
            rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        sonar = to_array(sonar_msg)
        cv2.imwrite(f'{args.out}_rgb.png', rgb)
        cv2.imwrite(f'{args.out}_sonar.png', sonar)
        saved.append(True)
        print(f'rgb {rgb.shape} enc={rgb_msg.encoding}; '
              f'sonar {sonar.shape} enc={sonar_msg.encoding}')
        print(f'stamps rgb={rgb_msg.header.stamp.sec}.{rgb_msg.header.stamp.nanosec} '
              f'sonar={sonar_msg.header.stamp.sec}.{sonar_msg.header.stamp.nanosec}')

    sync = ApproximateTimeSynchronizer(
        [Subscriber(node, Image, args.rgb_topic, qos_profile=qos),
         Subscriber(node, Image, args.sonar_topic, qos_profile=qos)],
        queue_size=10, slop=args.slop)
    sync.registerCallback(on_pair)

    try:
        while rclpy.ok() and not saved:
            rclpy.spin_once(node, timeout_sec=0.5)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0 if saved else 1


if __name__ == '__main__':
    sys.exit(main())
