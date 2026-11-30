#!/usr/bin/env python3
"""Sample the AUV pose from odometry and print a compact table.

    python3 tools/monitor_pose.py --count 15 --period 1.0
"""
import argparse
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from nav_msgs.msg import Odometry


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def rpy_of(q):
    # body-in-world rotation, ZYX convention
    sinr = 2.0 * (q.w * q.x + q.y * q.z)
    cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr, cosr)
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x))))
    yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                     1.0 - 2.0 * (q.y * q.y + q.z * q.z))
    return roll, pitch, yaw


class Monitor(Node):

    def __init__(self, args):
        super().__init__('pose_monitor')
        self.args = args
        self.count = 0
        self.last = 0.0
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, args.topic, self.on_odom, qos)

    def on_odom(self, msg):
        if self.count >= self.args.count:
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.count > 0 and now - self.last < self.args.period:
            return
        self.last = now
        self.count += 1
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        v = msg.twist.twist.linear
        roll, pitch, yaw = rpy_of(q)
        print(f'{self.count:3d}  x={p.x:+7.3f} y={p.y:+7.3f} '
              f'z={p.z:+7.3f} v=({v.x:+6.2f},{v.y:+6.2f},{v.z:+6.2f}) '
              f'rpy=({math.degrees(roll):+6.1f},{math.degrees(pitch):+6.1f},'
              f'{math.degrees(yaw):+6.1f})',
              flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--topic',
                        default='/stonefish_ros2/GIRONA500/odometry')
    parser.add_argument('--count', type=int, default=15)
    parser.add_argument('--period', type=float, default=1.0)
    args = parser.parse_args()
    rclpy.init()
    node = Monitor(args)
    try:
        while rclpy.ok() and node.count < args.count:
            rclpy.spin_once(node, timeout_sec=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
