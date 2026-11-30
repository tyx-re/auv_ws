#!/usr/bin/env python3
"""Park the AUV at a world-NED pose with quadratic-setpoint compensation.

Stonefish thrusters produce thrust proportional to setpoint**2 (FDThrust),
so small normalized commands create almost no force and a plain PD hold lets
the hull coast through the target.  This node inverts that curve with a
square-root shaping, then applies an acceleration-style PD plus a vertical
integral, and publishes the result on ``cmd_vel``.  ``station_keeping``
forwards manual commands 1:1 to ``cmd_vel_hold``, so the shared controller
stack is unchanged.

    python3 tools/park.py --x 1.5 --y 2.0 --z 4.2 --yaw 0.0
"""
import argparse
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

ODOM_TOPIC = '/stonefish_ros2/GIRONA500/odometry'


def yaw_from_quaternion(q):
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def rotation_matrix(q):
    """Body-in-world rotation matrix (rows), NED body axes."""
    x, y, z, w = q
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),
         2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z),
         2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x),
         1.0 - 2.0 * (x * x + y * y)),
    )


def body_to_world(r, v):
    return (r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2],
            r[1][0] * v[0] + r[1][1] * v[1] + r[1][2] * v[2],
            r[2][0] * v[0] + r[2][1] * v[1] + r[2][2] * v[2])


def world_to_body(r, v):
    return (r[0][0] * v[0] + r[1][0] * v[1] + r[2][0] * v[2],
            r[0][1] * v[0] + r[1][1] * v[1] + r[2][1] * v[2],
            r[0][2] * v[0] + r[1][2] * v[1] + r[2][2] * v[2])


def clamp(value, limit):
    return max(-limit, min(limit, value))


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def shape(value):
    """Invert thrust ~ command**2: |thrust| maps to sqrt(|thrust|)."""
    return math.copysign(math.sqrt(abs(value)), value)


class Park(Node):

    def __init__(self, args):
        super().__init__('park')
        self.args = args
        self.odom = None
        self.integral = [0.0, 0.0, 0.0]
        self.last = None
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, qos)
        self.create_timer(0.05, self.tick)

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = {
            'pos': (p.position.x, p.position.y, p.position.z),
            'quat': (p.orientation.x, p.orientation.y, p.orientation.z,
                     p.orientation.w),
            'vel': (msg.twist.twist.linear.x, msg.twist.twist.linear.y,
                    msg.twist.twist.linear.z),
            'wz': msg.twist.twist.angular.z,
        }

    def tick(self):
        now = self.get_clock().now()
        dt = 0.0 if self.last is None else \
            max(0.0, min((now - self.last).nanoseconds * 1e-9, 0.2))
        self.last = now
        if self.odom is None:
            return

        r = rotation_matrix(self.odom['quat'])
        pos = self.odom['pos']
        v_world = body_to_world(r, self.odom['vel'])
        e = [self.args.x - pos[0], self.args.y - pos[1],
             self.args.z - pos[2]]

        # Small deadband so a settled vehicle is not dithering the ducts.
        e = [0.0 if abs(v) < self.args.deadband else v for v in e]
        # Velocity noise at rest (~2-5 cm/s) would otherwise ride the damping
        # term straight into the tilt servos, whose sign flips chatter the
        # ducts and rock the hull.
        v_world = [
            0.0 if abs(v) < self.args.vel_deadband else v for v in v_world
        ]

        limit = self.args.integral_limit / max(self.args.ki, 1e-9)
        self.integral = [
            clamp(self.integral[i] + e[i] * dt, limit) for i in range(3)
        ]

        a_world = [
            self.args.kp * e[i] - self.args.kd * v_world[i]
            + self.args.ki * self.integral[i] for i in range(3)
        ]
        # The square root has infinite slope at zero, so keep sub-threshold
        # demands from turning into servo chatter.
        a_world = [
            0.0 if abs(a) < self.args.a_deadband else a for a in a_world
        ]
        a_body = world_to_body(r, a_world)

        surge = clamp(shape(a_body[0]), self.args.max_surge)
        sway = clamp(shape(a_body[1]), self.args.max_sway)
        heave = clamp(shape(a_body[2]), self.args.max_heave)

        yaw = yaw_from_quaternion(self.odom['quat'])
        yaw_err = wrap(self.args.yaw - yaw)
        if abs(yaw_err) < self.args.yaw_deadband:
            yaw_err = 0.0
        yaw_cmd = clamp(
            shape(self.args.kp_yaw * yaw_err - self.args.kd_yaw * self.odom['wz']),
            self.args.max_yaw)

        msg = Twist()
        msg.linear.x = surge
        msg.linear.y = -sway
        msg.linear.z = -heave
        msg.angular.z = -yaw_cmd
        self.pub.publish(msg)

        self.count = getattr(self, 'count', 0) + 1
        if self.count % 20 == 0:
            self.get_logger().info(
                f'pos=({pos[0]:5.2f},{pos[1]:5.2f},{pos[2]:5.2f}) '
                f'err=({e[0]:+5.2f},{e[1]:+5.2f},{e[2]:+5.2f}) '
                f'cmd=({surge:+5.2f},{sway:+5.2f},{heave:+5.2f},'
                f'{yaw_cmd:+5.2f})')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--x', type=float, required=True)
    parser.add_argument('--y', type=float, required=True)
    parser.add_argument('--z', type=float, required=True)
    parser.add_argument('--yaw', type=float, default=0.0)
    parser.add_argument('--kp', type=float, default=0.45)
    parser.add_argument('--kd', type=float, default=1.4)
    parser.add_argument('--ki', type=float, default=0.01)
    parser.add_argument('--integral-limit', type=float, default=0.2)
    parser.add_argument('--kp-yaw', type=float, default=0.4)
    parser.add_argument('--kd-yaw', type=float, default=0.5)
    parser.add_argument('--deadband', type=float, default=0.02)
    parser.add_argument('--vel-deadband', type=float, default=0.05)
    parser.add_argument('--a-deadband', type=float, default=0.01)
    parser.add_argument('--yaw-deadband', type=float, default=0.02)
    parser.add_argument('--max-surge', type=float, default=1.0)
    parser.add_argument('--max-sway', type=float, default=0.6)
    parser.add_argument('--max-heave', type=float, default=1.0)
    parser.add_argument('--max-yaw', type=float, default=0.8)
    args = parser.parse_args()

    rclpy.init()
    node = Park(args)
    node.get_logger().info(
        f'parking at x={args.x} y={args.y} z={args.z} yaw={args.yaw}')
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
