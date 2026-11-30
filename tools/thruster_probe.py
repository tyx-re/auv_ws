#!/usr/bin/env python3
"""Drive one duct at a time and measure its thrust direction.

thruster_controller must be stopped first, otherwise its 50 Hz zero commands
overwrite ours.  Servo setpoints are held at zero so all ducts stay in the
CAD (q = 0) pose.

    python3 tools/thruster_probe.py

The odometry twist is already in the body NED frame (x forward, y starboard,
z down), so the measured steady-state velocity direction is the duct's thrust
direction (up to drag anisotropy).
"""
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

THRUSTERS = '/stonefish_ros2/GIRONA500/thrusters'
SERVOS = '/stonefish_ros2/GIRONA500/servos'
ODOM = '/stonefish_ros2/GIRONA500/odometry'
JOINTS = ['GIRONA500/TiltBowPort', 'GIRONA500/TiltBowStarboard',
          'GIRONA500/TiltSternStarboard', 'GIRONA500/TiltSternPort']
NAMES = ['T1 bow-port', 'T2 bow-stbd', 'T3 stern-stbd', 'T4 stern-port']


class ThrusterProbe(Node):

    def __init__(self):
        super().__init__('thruster_probe')
        self.odom = None
        self.thruster_pub = self.create_publisher(Float64MultiArray, THRUSTERS, 10)
        self.servo_pub = self.create_publisher(JointState, SERVOS, 10)
        self.create_subscription(Odometry, ODOM, self.on_odom, 10)
        self.create_subscription(Float64MultiArray, THRUSTERS,
                                 self.on_thrusters, 10)
        self.applied = None

    def on_odom(self, msg):
        p = msg.pose.pose
        t = msg.twist.twist
        self.odom = dict(
            pos=(p.position.x, p.position.y, p.position.z),
            vel=(t.linear.x, t.linear.y, t.linear.z),
            ang=(t.angular.x, t.angular.y, t.angular.z))

    def on_thrusters(self, msg):
        self.applied = list(msg.data)

    def servos_neutral(self):
        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(JOINTS)
        js.position = [0.0, 0.0, 0.0, 0.0]
        self.servo_pub.publish(js)

    def run(self, seconds, thrusters):
        msg = Float64MultiArray()
        msg.data = [float(v) for v in thrusters]
        samples = []
        end = time.time() + seconds
        next_servo = 0.0
        while time.time() < end:
            self.thruster_pub.publish(msg)
            now = time.time()
            if now >= next_servo:
                self.servos_neutral()
                next_servo = now + 0.1
            rclpy.spin_once(self, timeout_sec=0.01)
            if self.odom is not None:
                samples.append((self.odom['vel'], self.odom['ang']))
        if not samples:
            return None
        tail = samples[-max(1, len(samples) // 2):]
        n = len(tail)
        v = [sum(s[0][i] for s in tail) / n for i in range(3)]
        w = [sum(s[1][i] for s in tail) / n for i in range(3)]
        return v, w


def main():
    rclpy.init()
    node = ThrusterProbe()
    try:
        node.run(3.0, (0, 0, 0, 0))
        print(f'start pos={tuple(round(x, 2) for x in node.odom["pos"])}'
              f'  applied={node.applied}', flush=True)
        for i, name in enumerate(NAMES):
            cmd = [0.0] * 4
            cmd[i] = 1.0
            node.run(4.0, cmd)                # spin up
            v, w = node.run(1.5, cmd)
            node.run(3.0, (0, 0, 0, 0))       # stop / settle
            print(f'{name} +1.0: v=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) '
                  f'w=({w[0]:+.2f},{w[1]:+.2f},{w[2]:+.2f}) '
                  f'applied={node.applied}', flush=True)
    finally:
        node.run(1.0, (0, 0, 0, 0))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
