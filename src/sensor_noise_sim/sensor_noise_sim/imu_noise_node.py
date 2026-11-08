#!/usr/bin/env python3
"""Add realistic IMU noise to the simulated D456 inertial stream.

The simulated IMU is noise-free unless the scenario adds ``<noise>``.  This
node republishes the D456 IMU with the error sources of a MEMS IMU mounted on
a thruster-driven AUV:

* white Gaussian noise on acceleration and angular velocity,
* slowly drifting bias (random walk),
* optional sinusoidal thruster vibration.

Orientation and covariance of the input are preserved except for the
acceleration/angular-velocity variances, which are updated to match the
injected noise.  Output topic: ``.../imu_noisy``.
"""

import zlib

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (HistoryPolicy, QoSProfile, ReliabilityPolicy)

from sensor_msgs.msg import Imu

from .image_utils import split_csv
from .noise_models import apply_imu_noise, new_imu_noise_state


class ImuNoiseNode(Node):
    """Republish IMU messages with white noise, bias drift and vibration."""

    def __init__(self):
        super().__init__('imu_noise_node')

        self.declare_parameter(
            'input_topics', '/stonefish_ros2/GIRONA500/d456/imu')
        self.declare_parameter('output_topics', '')
        self.declare_parameter('output_suffix', '_noisy')

        self.declare_parameter('accel_sigma', 0.02)
        self.declare_parameter('gyro_sigma', 0.002)
        self.declare_parameter('accel_bias_rw', 0.001)
        self.declare_parameter('gyro_bias_rw', 0.0001)
        self.declare_parameter('vibration_accel', 0.0)
        self.declare_parameter('vibration_frequency_hz', 40.0)
        self.declare_parameter('fallback_dt', 0.005)

        self.declare_parameter('lazy_publish', True)
        self.declare_parameter('seed', 0)
        self.declare_parameter('threads', 1)
        self.declare_parameter('qos_depth', 10)

        self.input_topics = split_csv(self.get_parameter('input_topics').value)
        if not self.input_topics:
            raise RuntimeError('no input topics configured')

        suffix = str(self.get_parameter('output_suffix').value)
        outputs = split_csv(self.get_parameter('output_topics').value)
        if outputs and len(outputs) != len(self.input_topics):
            raise RuntimeError(
                f'output_topics has {len(outputs)} entries but there are '
                f'{len(self.input_topics)} input topics')
        self.output_topics = outputs or [topic + suffix
                                         for topic in self.input_topics]

        self.accel_sigma = float(self.get_parameter('accel_sigma').value)
        self.gyro_sigma = float(self.get_parameter('gyro_sigma').value)
        self.accel_bias_rw = float(
            self.get_parameter('accel_bias_rw').value)
        self.gyro_bias_rw = float(self.get_parameter('gyro_bias_rw').value)
        self.vibration_accel = float(
            self.get_parameter('vibration_accel').value)
        self.vibration_frequency_hz = float(
            self.get_parameter('vibration_frequency_hz').value)
        self.fallback_dt = float(self.get_parameter('fallback_dt').value)
        self.lazy_publish = bool(
            self.get_parameter('lazy_publish').value)

        seed = int(self.get_parameter('seed').value)
        self.rngs = [
            np.random.default_rng(
                (seed + zlib.crc32(topic.encode())) if seed != 0 else None)
            for topic in self.input_topics
        ]
        self.states = [new_imu_noise_state() for _ in self.input_topics]
        self.last_stamps = [None for _ in self.input_topics]

        # IMU streams are best-effort sensor data.  This is compatible with
        # both the bridge (best effort) and Stonefish's raw publisher
        # (reliable), since a best-effort subscriber matches either.
        qos = QoSProfile(
            depth=int(self.get_parameter('qos_depth').value),
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
        )

        self._group = ReentrantCallbackGroup()
        self._publishers = []
        self._subscriptions = []

        for index, topic in enumerate(self.input_topics):
            self._publishers.append(self.create_publisher(
                Imu, self.output_topics[index], qos))
            self._subscriptions.append(self.create_subscription(
                Imu, topic, self._make_callback(index), qos,
                callback_group=self._group))

        self.get_logger().info(
            f'IMU noise: {len(self.input_topics)} stream(s), '
            f'accel sigma={self.accel_sigma} m/s^2, '
            f'gyro sigma={self.gyro_sigma} rad/s, '
            f'bias rw={self.accel_bias_rw}/{self.gyro_bias_rw}, '
            f'vibration={self.vibration_accel} m/s^2 @ '
            f'{self.vibration_frequency_hz} Hz')
        for clean, noisy in zip(self.input_topics, self.output_topics):
            self.get_logger().info(f'  {clean} -> {noisy}')

    def _make_callback(self, index):
        def callback(msg):
            self._on_imu(index, msg)
        return callback

    def _stamp_seconds(self, stamp):
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _dt(self, index, msg):
        stamp = self._stamp_seconds(msg.header.stamp)
        previous = self.last_stamps[index]
        self.last_stamps[index] = stamp
        if previous is None:
            return self.fallback_dt
        dt = stamp - previous
        # A zero/negative or very large step (paused simulation) would break
        # the random-walk integration; fall back to the nominal period.
        if dt <= 0.0 or dt > 1.0:
            return self.fallback_dt
        return dt

    def _on_imu(self, index, msg):
        if (self.lazy_publish
                and self._publishers[index].get_subscription_count() == 0):
            return

        accel = np.array([msg.linear_acceleration.x,
                          msg.linear_acceleration.y,
                          msg.linear_acceleration.z], dtype=np.float32)
        gyro = np.array([msg.angular_velocity.x,
                         msg.angular_velocity.y,
                         msg.angular_velocity.z], dtype=np.float32)
        accel_noisy, gyro_noisy = apply_imu_noise(
            accel, gyro, self._dt(index, msg),
            state=self.states[index],
            accel_sigma=self.accel_sigma,
            gyro_sigma=self.gyro_sigma,
            accel_bias_rw=self.accel_bias_rw,
            gyro_bias_rw=self.gyro_bias_rw,
            vibration_accel=self.vibration_accel,
            vibration_frequency_hz=self.vibration_frequency_hz,
            rng=self.rngs[index],
        )

        msg.linear_acceleration.x = float(accel_noisy[0])
        msg.linear_acceleration.y = float(accel_noisy[1])
        msg.linear_acceleration.z = float(accel_noisy[2])
        msg.angular_velocity.x = float(gyro_noisy[0])
        msg.angular_velocity.y = float(gyro_noisy[1])
        msg.angular_velocity.z = float(gyro_noisy[2])

        self._set_covariance(msg.linear_acceleration_covariance,
                             self.accel_sigma)
        self._set_covariance(msg.angular_velocity_covariance,
                             self.gyro_sigma)
        self._publishers[index].publish(msg)

    @staticmethod
    def _set_covariance(covariance, sigma):
        variance = float(sigma) ** 2
        covariance[0] = variance
        covariance[4] = variance
        covariance[8] = variance


def main(args=None):
    rclpy.init(args=args)
    node = ImuNoiseNode()
    executor = MultiThreadedExecutor(
        num_threads=max(1, int(node.get_parameter('threads').value)))
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
