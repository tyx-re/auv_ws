#!/usr/bin/env python3
"""Drive the AUV to a world-NED point with a pure proportional velocity loop.

Used for positioning during sensor experiments: station_keeping's hold loop
orbits this hull when it chases a distant point, while a capped velocity
command (no derivative or integral term) settles smoothly.

    python3 tools/drive_to.py --x 1.6 --y 2.0 --z 4.25 --yaw 0.0

Manual ``cmd_vel`` messages take precedence over the hold in
``station_keeping``, which retargets to the pose reached when this tool stops.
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


class DriveTo(Node):

    def __init__(self, args):
        super().__init__('drive_to')
        self.args = args
        self.odom = None
        self.done = False
        self.stable = 0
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
        if self.odom is None or self.done:
            return
        x, y, z, yaw = self.odom
        ex, ey, ez = self.args.x - x, self.args.y - y, self.args.z - z
        err = math.sqrt(ex * ex + ey * ey + ez * ez)
        yaw_err_now = wrap(self.args.yaw - yaw)
        if err < self.args.tol and abs(yaw_err_now) < self.args.yaw_tol:
            self.stable += 1
            if self.stable >= 10:
                self.done = True
                self.pub.publish(Twist())
                self.get_logger().info(
                    f'reached x={x:.2f} y={y:.2f} z={z:.2f}')
                return
        else:
            self.stable = 0

        # World-frame desired velocity, capped.
        vw = [self.args.gain * ex, self.args.gain * ey,
              self.args.gain * ez]
        norm = math.sqrt(sum(v * v for v in vw))
        if norm > self.args.speed:
            vw = [v * self.args.speed / norm for v in vw]

        # World NED -> body NED (forward, starboard, down).
        c, s = math.cos(yaw), math.sin(yaw)
        forward = c * vw[0] + s * vw[1]
        starboard = -s * vw[0] + c * vw[1]
        down = vw[2]

        msg = Twist()
        msg.linear.x = forward
        msg.linear.y = -starboard          # REP-103: +y is port
        msg.linear.z = -down               # REP-103: +z is up
        yaw_err = yaw_err_now
        msg.angular.z = -clamp(0.15 * yaw_err, self.args.yaw_rate)
        self.pub.publish(msg)

        if int(self.get_clock().now().nanoseconds / 1e9) % 2 == 0:
            pass  # throttled logging handled below via count

        self.count = getattr(self, 'count', 0) + 1
        if self.count % 20 == 0:
            self.get_logger().info(
                f'{err:5.2f} m to go; pos=({x:5.2f},{y:5.2f},{z:5.2f}) '
                f'yaw={yaw:5.2f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--x', type=float, required=True)
    parser.add_argument('--y', type=float, required=True)
    parser.add_argument('--z', type=float, required=True)
    parser.add_argument('--yaw', type=float, default=0.0)
    parser.add_argument('--speed', type=float, default=0.3,
                        help='max commanded speed [m/s]')
    parser.add_argument('--gain', type=float, default=0.6,
                        help='proportional gain [1/s]')
    parser.add_argument('--tol', type=float, default=0.15)
    parser.add_argument('--yaw-tol', type=float, default=0.1)
    parser.add_argument('--yaw-rate', type=float, default=0.2)
    parser.add_argument('--timeout', type=float, default=120.0)
    args = parser.parse_args()

    rclpy.init()
    node = DriveTo(args)
    start = node.get_clock().now()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
            if (node.get_clock().now() - start).nanoseconds * 1e-9 > args.timeout:
                node.get_logger().warn('timeout, stopping')
                break
    finally:
        node.pub.publish(Twist())
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
