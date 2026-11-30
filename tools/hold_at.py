#!/usr/bin/env python3
"""Continuously hold the AUV at a world-NED pose (no exit).

Unlike ``station_keeping``'s hold loop (which orbits this hull when the
target is far and is disabled while manual commands arrive), this publishes a
capped proportional velocity command at 20 Hz forever.  Run it in the
background to keep the vehicle parked for a sensor experiment:

    python3 tools/hold_at.py --x 1.7 --y 1.9 --z 4.3 --yaw 0.08

Stopping it hands control back to ``station_keeping``, which retargets to the
final pose.
"""
import argparse
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


def yaw_from_quaternion(q):
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, limit):
    return max(-limit, min(limit, value))


class HoldAt(Node):

    def __init__(self, args):
        super().__init__('hold_at')
        self.args = args
        self.odom = None
        self.integral_z = 0.0
        self.last = None
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(
            Odometry, '/stonefish_ros2/GIRONA500/odometry', self.on_odom, 10)
        self.create_timer(0.05, self.tick)

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, p.position.z,
                     yaw_from_quaternion((p.orientation.x, p.orientation.y,
                                          p.orientation.z, p.orientation.w)))

    def tick(self):
        now = self.get_clock().now()
        dt = 0.0 if self.last is None else \
            (now - self.last).nanoseconds * 1e-9
        self.last = now
        if self.odom is None:
            return

        x, y, z, yaw = self.odom
        ex, ey, ez = self.args.x - x, self.args.y - y, self.args.z - z

        # Integral only on the vertical axis: it cancels the small positive
        # buoyancy without introducing drift in x/y.
        self.integral_z = clamp(
            self.integral_z + ez * dt, self.args.integral_limit)

        vw = [self.args.gain * ex, self.args.gain * ey,
              self.args.gain * ez + self.integral_z]
        norm = math.sqrt(sum(v * v for v in vw))
        if norm > self.args.speed:
            vw = [v * self.args.speed / norm for v in vw]

        c, s = math.cos(yaw), math.sin(yaw)
        forward = c * vw[0] + s * vw[1]
        starboard = -s * vw[0] + c * vw[1]

        msg = Twist()
        msg.linear.x = forward
        msg.linear.y = -starboard          # REP-103: +y is port
        msg.linear.z = -vw[2]              # REP-103: +z is up
        yaw_err = wrap(self.args.yaw - yaw)
        msg.angular.z = -clamp(0.12 * yaw_err, self.args.yaw_rate)
        self.pub.publish(msg)

        self.count = getattr(self, 'count', 0) + 1
        if self.count % (20 * self.args.log_every) == 0:
            self.get_logger().info(
                f'err=({ex:5.2f},{ey:5.2f},{ez:5.2f}) '
                f'pos=({x:5.2f},{y:5.2f},{z:5.2f}) yaw={yaw:5.2f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--x', type=float, required=True)
    parser.add_argument('--y', type=float, required=True)
    parser.add_argument('--z', type=float, required=True)
    parser.add_argument('--yaw', type=float, default=0.0)
    parser.add_argument('--speed', type=float, default=0.25)
    parser.add_argument('--gain', type=float, default=0.8)
    parser.add_argument('--integral-limit', type=float, default=0.15)
    parser.add_argument('--yaw-rate', type=float, default=0.15)
    parser.add_argument('--log-every', type=float, default=5.0,
                        help='seconds between status lines')
    args = parser.parse_args()

    rclpy.init()
    node = HoldAt(args)
    node.get_logger().info(
        f'holding x={args.x} y={args.y} z={args.z} yaw={args.yaw}')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
