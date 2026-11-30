#!/usr/bin/env python3
"""Drive the local Stonefish AUV from the remote GR00T HTTP policy.

Run the inference server on the GPU host, expose it through
``tools/vln/ssh_tunnel.py``, then start this node instead of
``thruster_controller``.  It subscribes to the raw Stonefish sensors, builds
the same observation schema the policy was trained on, and publishes the
predicted servo/thruster commands directly.

    PYTHONNOUSERSITE=1 bash -c '
      source /opt/ros/humble/setup.bash
      source install/setup.bash
      export PYTHONPATH=/home/tyx/vln_client_libs:$PYTHONPATH
      python3 tools/vln/vln_policy_client.py \
        --instruction "Navigate to the rust-colored mine that is closer to you."'
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import threading
import time

import cv2
import json_numpy
import numpy as np
import requests
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import FluidPressure, Image, Imu, JointState
from std_msgs.msg import Float64MultiArray
from stonefish_ros2.msg import DVL, ThrusterState

json_numpy.patch()

JOINT_NAMES = ('TiltBowPort', 'TiltBowStarboard',
               'TiltSternStarboard', 'TiltSternPort')
IMG_H, IMG_W = 240, 320


def ordered_joints(msg):
    pos = [0.0] * len(JOINT_NAMES)
    vel = [0.0] * len(JOINT_NAMES)
    n = min(len(msg.name), len(msg.position))
    for k in range(n):
        short = msg.name[k].split('/')[-1]
        if short in JOINT_NAMES:
            i = JOINT_NAMES.index(short)
            pos[i] = float(msg.position[k])
            if k < len(msg.velocity):
                vel[i] = float(msg.velocity[k])
    return pos, vel


def sonar_frame(msg):
    """FLS mono 500x256 -> the 320x240 3-channel letterbox used in training."""
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width)
    img = np.rot90(img, 1)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    scale = min(IMG_W / w, IMG_H / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
    x0, y0 = (IMG_W - nw) // 2, (IMG_H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def ego_frame(msg):
    arr = np.frombuffer(msg.data, np.uint8).reshape(
        msg.height, msg.width, 3)
    if msg.encoding == 'bgr8':
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return cv2.resize(arr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)


class PolicyClient(Node):

    def __init__(self, args):
        super().__init__('vln_policy_client')
        self.args = args
        self.ns = f'/stonefish_ros2/{args.robot_name}'
        self.url = args.server_url
        self.instruction = args.instruction
        self.last_pwm = [0.0] * 4

        self.ego = None
        self.fls = None
        self.odom = None
        self.dvl = None
        self.imu = None
        self.pressure = None
        self.servo_state = None
        self.thruster_rpm = [0.0] * 4

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE,
                         history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(
            Image, f'{self.ns}/d456/color/image_color', self.on_ego, qos)
        self.create_subscription(
            Image, f'{self.ns}/fls/image', self.on_fls, qos)
        self.create_subscription(
            Odometry, f'{self.ns}/odometry', self.on_odom, 10)
        self.create_subscription(DVL, f'{self.ns}/dvl', self.on_dvl, 10)
        self.create_subscription(Imu, f'{self.ns}/imu', self.on_imu, 10)
        self.create_subscription(
            FluidPressure, f'{self.ns}/pressure', self.on_pressure, 10)
        self.create_subscription(
            JointState, f'{self.ns}/servo_states', self.on_servo_state, 10)
        self.create_subscription(
            ThrusterState, f'{self.ns}/thruster_states',
            self.on_thruster_state, 10)

        # Raw policy actions go to the guard node in auv_control; it applies
        # angle continuity, rate limits and hold-timeout before publishing to
        # the simulator.
        self.servo_pub = self.create_publisher(
            JointState, args.raw_servo_topic, 10)
        self.thruster_pub = self.create_publisher(
            Float64MultiArray, args.raw_thruster_topic, 10)
        self.create_subscription(
            Float64MultiArray, f'{self.ns}/thrusters',
            self.on_applied_pwm, 10)

        # Inference thread + action buffer: the model chunk is executed at the
        # training rate (10 Hz).  Holding the last action while the next HTTP
        # query runs (1-4 s) badly overshoots; an empty buffer now means zero.
        self._lock = threading.Lock()
        self._buffer = None
        self._next = None
        self._buffer_idx = 0
        self._querying = False
        self._stop = False
        self._underruns = 0
        self._queries = 0
        self._thread = threading.Thread(target=self._producer, daemon=True)

    # --- sensor callbacks -------------------------------------------------
    def on_ego(self, msg):
        try:
            self.ego = ego_frame(msg)
        except Exception as exc:
            self.get_logger().warn(f'ego failed: {exc}')

    def on_fls(self, msg):
        try:
            self.fls = sonar_frame(msg)
        except Exception as exc:
            self.get_logger().warn(f'fls failed: {exc}')

    def on_odom(self, msg):
        p = msg.pose.pose
        self.odom = (p.position.x, p.position.y, p.position.z)

    def on_dvl(self, msg):
        self.dvl = ([msg.velocity.x, msg.velocity.y, msg.velocity.z],
                    float(msg.altitude))

    def on_imu(self, msg):
        a, l = msg.angular_velocity, msg.linear_acceleration
        self.imu = ([a.x, a.y, a.z], [l.x, l.y, l.z])

    def on_pressure(self, msg):
        self.pressure = float(msg.fluid_pressure)

    def on_servo_state(self, msg):
        self.servo_state = ordered_joints(msg)

    def on_thruster_state(self, msg):
        self.thruster_rpm = [float(v) for v in msg.rpm]

    def on_applied_pwm(self, msg):
        # The guard's rate-limited command is what the thrusters actually get;
        # it is also what the policy saw as ``state.pwm`` during training.
        self.last_pwm = [float(v) for v in msg.data[:4]]

    # --- observation ------------------------------------------------------
    def ready(self):
        return all(v is not None for v in (
            self.ego, self.fls, self.odom, self.dvl, self.imu,
            self.pressure, self.servo_state))

    def build_obs(self):
        joint_pos, joint_v = self.servo_state
        dvl_v, altitude = self.dvl
        imu_av, imu_la = self.imu
        return {
            'video.ego': self.ego[None].astype(np.uint8),
            'video.sonar': self.fls[None].astype(np.uint8),
            'state.joint_pos': np.array([joint_pos], dtype=np.float64),
            'state.pwm': np.array([self.last_pwm], dtype=np.float64),
            'state.joint_v': np.array([joint_v], dtype=np.float64),
            'state.dvl_v': np.array([dvl_v], dtype=np.float64),
            'state.imu_av': np.array([imu_av], dtype=np.float64),
            'state.imu_la': np.array([imu_la], dtype=np.float64),
            'state.pressure': np.array([[self.pressure]], dtype=np.float64),
            'state.dvl_h': np.array([[max(altitude, 0.0)]], dtype=np.float64),
            'annotation.human.action.task_description': [self.instruction],
        }

    # --- control ----------------------------------------------------------
    def publish_action(self, joint_pos, pwm):
        pwm = np.clip(np.asarray(pwm, dtype=np.float64), -1.0, 1.0)
        angles = np.clip(np.asarray(joint_pos, dtype=np.float64),
                         -1.5, 1.5)
        joints = JointState()
        joints.header.stamp = self.get_clock().now().to_msg()
        joints.name = [f'{self.args.robot_name}/{n}' for n in JOINT_NAMES]
        joints.position = [float(v) for v in angles]
        self.servo_pub.publish(joints)

        msg = Float64MultiArray()
        msg.data = [float(v) for v in pwm]
        self.thruster_pub.publish(msg)
        # last_pwm is fed back from the guard's applied command topic.

    def zero(self):
        self.publish_action([0.0] * 4, [0.0] * 4)

    def query(self, obs):
        t0 = time.time()
        resp = requests.post(self.url, json={'observation': obs},
                             timeout=self.args.timeout)
        resp.raise_for_status()
        data = resp.json()
        # Gr00tPolicy.get_action returns (action, target); the HTTP server
        # serialises that tuple as a 2-element JSON array.
        if isinstance(data, list) and len(data) == 2:
            action, target = data
        elif isinstance(data, dict):
            action, target = data, {}
        else:
            raise RuntimeError(f'unexpected response: {type(data)}')
        dt = time.time() - t0
        aj = np.asarray(action['action.joint_pos'])
        ap = np.asarray(action['action.pwm'])
        if aj.ndim == 3:
            aj, ap = aj[0], ap[0]
        return aj, ap, target, dt

    def _producer(self):
        while not self._stop and rclpy.ok():
            with self._lock:
                need = self._next is None and not self._querying
            if not need:
                time.sleep(0.02)
                continue
            if not self.ready():
                time.sleep(0.05)
                continue
            if self.dvl[1] < 0.25:
                time.sleep(0.1)
                continue
            obs = self.build_obs()
            with self._lock:
                self._querying = True
            try:
                aj, ap, target, dt = self.query(obs)
                with self._lock:
                    self._next = (aj, ap)
                    self._queries += 1
                self.get_logger().info(
                    f'query {dt:.2f}s  pwm0={np.round(ap[0], 2)}  '
                    f'joint0={np.round(aj[0], 2)}')
            except Exception as exc:
                self.get_logger().error(f'inference failed: {exc}')
                time.sleep(0.5)
            finally:
                with self._lock:
                    self._querying = False

    def run(self):
        self.get_logger().info(
            f'waiting for sensors; instruction="{self.instruction}"')
        self._thread.start()
        deadline = time.monotonic() + self.args.duration
        period = 1.0 / max(self.args.action_rate, 1.0)
        try:
            while rclpy.ok() and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=0.002)
                if not self.ready():
                    time.sleep(0.05)
                    continue
                if self.dvl[1] < 0.25:
                    self.get_logger().warn(
                        f'altitude {self.dvl[1]:.2f} too low; zero command',
                        throttle_duration_sec=2.0)
                    self.zero()
                    time.sleep(period)
                    continue
                with self._lock:
                    act = None
                    if (self._buffer is None
                            or self._buffer_idx >= len(self._buffer[0])):
                        # Double buffer: consume the prefetched chunk while the
                        # producer already runs the next query.
                        self._buffer = self._next
                        self._next = None
                        self._buffer_idx = 0
                    if self._buffer is not None:
                        aj, ap = self._buffer
                        i = self._buffer_idx
                        self._buffer_idx += 1
                        act = (aj[i], ap[i])
                        if self._buffer_idx >= len(aj):
                            self._buffer = None
                    else:
                        self._underruns += 1
                if act is not None and not self.args.dry_run:
                    self.publish_action(*act)
                else:
                    self.zero()
                time.sleep(period)
        finally:
            self._stop = True
            self._thread.join(timeout=5.0)
            self.zero()
            self.get_logger().info(
                f'done; queries={self._queries} underruns={self._underruns}')


def parse_args(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--server-url', default='http://127.0.0.1:18000/act')
    p.add_argument('--raw-servo-topic', default='/policy/servos')
    p.add_argument('--raw-thruster-topic', default='/policy/thrusters')
    p.add_argument('--instruction',
                   default='Navigate to the rust-colored mine that is closer '
                           'to you.')
    p.add_argument('--robot-name', default='GIRONA500')
    p.add_argument('--duration', type=float, default=60.0)
    p.add_argument('--action-rate', type=float, default=10.0)
    p.add_argument('--execute-steps', type=int, default=4)
    p.add_argument('--timeout', type=float, default=60.0)
    p.add_argument('--dry-run', action='store_true')
    return p.parse_known_args(argv)


def main(argv=None):
    args, ros_args = parse_args(sys.argv[1:] if argv is None else argv)
    rclpy.init(args=ros_args)
    node = None
    try:
        node = PolicyClient(args)
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            try:
                node.zero()
            except Exception:
                pass
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
