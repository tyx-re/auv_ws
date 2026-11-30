#!/usr/bin/env python3
"""Clean axis-calibration probe for the Stonefish AUV.

Odometry lesson (Stonefish 1.5 Odometry.cpp): the published quaternion is the
INVERSE (world-in-body) rotation, and twist.linear / twist.angular are already
expressed in the body NED frame (x forward, y starboard, z down).

The probe commands one Twist component at a time, waits for the transient to
settle, then averages the body-frame velocity.  This measures the command ->
motion map without integrating position (position drifts with buoyancy).

    python3 tools/axis_probe.py
"""
import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


class Probe(Node):

    def __init__(self, cmd_topic):
        super().__init__('axis_probe')
        self.odom = None
        self.pub = self.create_publisher(Twist, cmd_topic, 10)
        self.create_subscription(
            Odometry, '/stonefish_ros2/GIRONA500/odometry', self.on_odom, 10)
        self.samples = []

    def on_odom(self, msg):
        p = msg.pose.pose
        t = msg.twist.twist
        self.odom = dict(
            pos=(p.position.x, p.position.y, p.position.z),
            quat=(p.orientation.x, p.orientation.y, p.orientation.z,
                  p.orientation.w),
            vel=(t.linear.x, t.linear.y, t.linear.z),
            ang=(t.angular.x, t.angular.y, t.angular.z))

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def drive(self, seconds, lin=(0.0, 0.0, 0.0), ang=(0.0, 0.0, 0.0),
              measure=False):
        """Publish a twist continuously for ``seconds``.

        The thruster controller zeroes the setpoints 0.5 s after the last
        message, so the command must be kept alive while measuring.
        """
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.linear.z = map(float, lin)
        msg.angular.x, msg.angular.y, msg.angular.z = map(float, ang)
        samples = []
        end = time.time() + seconds
        while time.time() < end:
            self.pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.01)
            if measure and self.odom is not None:
                samples.append((self.odom['vel'], self.odom['ang']))
        if not measure:
            return None
        n = max(len(samples), 1)
        v = [sum(s[0][i] for s in samples) / n for i in range(3)]
        w = [sum(s[1][i] for s in samples) / n for i in range(3)]
        return v, w

    def heading(self):
        x, y, z, w = self.odom['quat']
        # Quaternion is world-in-body, so the published yaw is -heading.
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return -yaw

    def run(self):
        self.drive(3.0)                          # settle with thrusters off
        p0 = self.odom['pos']
        print(f'start pos=({p0[0]:.2f},{p0[1]:.2f},{p0[2]:.2f}) '
              f'heading={self.heading():+.3f}', flush=True)

        tests = [
            ('surge +0.4', (0.4, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ('sway  +0.4', (0.0, 0.4, 0.0), (0.0, 0.0, 0.0)),
            ('heave +0.4', (0.0, 0.0, 0.4), (0.0, 0.0, 0.0)),
            ('yaw   +0.4', (0.0, 0.0, 0.0), (0.0, 0.0, 0.4)),
        ]
        for label, lin, ang in tests:
            self.drive(1.2, lin, ang)            # spin up
            v, w = self.drive(1.5, lin, ang, measure=True)
            self.drive(2.0)                      # stop and settle
            print(f'{label}: body v=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) '
                  f'w=({w[0]:+.2f},{w[1]:+.2f},{w[2]:+.2f}) '
                  f'heading={self.heading():+.3f}', flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    # thruster_controller is launched with cmd_vel_topic:=cmd_vel_hold in this
    # setup; station_keeping (the cmd_vel -> cmd_vel_hold bridge) is stopped.
    parser.add_argument('--topic', default='cmd_vel_hold')
    args = parser.parse_args()

    rclpy.init()
    node = Probe(args.topic)
    try:
        node.run()
    finally:
        node.drive(0.5)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
