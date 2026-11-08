#!/usr/bin/env python3
"""Degrade the simulated D456 depth stream like an underwater stereo sensor.

The raw Stonefish depth camera publishes 32FC1 metres (the realsense-ros
bridge republishes it as 16UC1 millimetres).  Underwater, IR/stereo depth
gets noisier with range, loses returns and produces occasional multi-path
outliers.  This node republishes the degraded map with the same encoding and
frame id:

    /stonefish_ros2/GIRONA500/d456/depth/image_depth
        -> /stonefish_ros2/GIRONA500/d456/depth/image_depth_noisy

Invalid pixels (``0``) stay invalid.
"""

import array
import zlib

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (HistoryPolicy, QoSProfile, ReliabilityPolicy)

from sensor_msgs.msg import Image

from .image_utils import split_csv
from .noise_models import apply_depth_noise


class DepthNoiseNode(Node):
    """Republish depth images with range-dependent underwater noise."""

    def __init__(self):
        super().__init__('depth_noise_node')

        self.declare_parameter(
            'input_topics',
            '/stonefish_ros2/GIRONA500/d456/depth/image_depth')
        self.declare_parameter('output_topics', '')
        self.declare_parameter('output_suffix', '_noisy')
        self.declare_parameter('millimetres_per_unit', 1000.0)

        self.declare_parameter('base_sigma_m', 0.01)
        self.declare_parameter('relative_sigma', 0.01)
        self.declare_parameter('dropout_probability', 0.01)
        self.declare_parameter('range_dropout_probability', 0.10)
        self.declare_parameter('outlier_probability', 0.005)
        self.declare_parameter('outlier_scale', 2.0)
        self.declare_parameter('range_m', 6.0)

        self.declare_parameter('lazy_publish', True)
        self.declare_parameter('seed', 0)
        self.declare_parameter('threads', 2)
        self.declare_parameter('qos_depth', 5)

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

        self.millimetres_per_unit = float(
            self.get_parameter('millimetres_per_unit').value)
        self.base_sigma_m = float(self.get_parameter('base_sigma_m').value)
        self.relative_sigma = float(
            self.get_parameter('relative_sigma').value)
        self.dropout_probability = float(
            self.get_parameter('dropout_probability').value)
        self.range_dropout_probability = float(
            self.get_parameter('range_dropout_probability').value)
        self.outlier_probability = float(
            self.get_parameter('outlier_probability').value)
        self.outlier_scale = float(
            self.get_parameter('outlier_scale').value)
        self.range_m = float(self.get_parameter('range_m').value)
        self.lazy_publish = bool(
            self.get_parameter('lazy_publish').value)

        seed = int(self.get_parameter('seed').value)
        self.rngs = [
            np.random.default_rng(
                (seed + zlib.crc32(topic.encode())) if seed != 0 else None)
            for topic in self.input_topics
        ]

        qos = QoSProfile(
            depth=int(self.get_parameter('qos_depth').value),
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self._group = ReentrantCallbackGroup()
        self._publishers = []
        self._subscriptions = []
        self._logged_errors = set()

        for index, topic in enumerate(self.input_topics):
            self._publishers.append(self.create_publisher(
                Image, self.output_topics[index], qos))
            self._subscriptions.append(self.create_subscription(
                Image, topic, self._make_callback(index), qos,
                callback_group=self._group))

        self.get_logger().info(
            f'Depth noise: {len(self.input_topics)} stream(s), '
            f'sigma={self.base_sigma_m} m + {self.relative_sigma} * range, '
            f'dropout={self.dropout_probability}+'
            f'{self.range_dropout_probability}*(r/{self.range_m} m)^2, '
            f'outliers={self.outlier_probability}')
        for clean, noisy in zip(self.input_topics, self.output_topics):
            self.get_logger().info(f'  {clean} -> {noisy}')

    def _make_callback(self, index):
        def callback(msg):
            self._on_image(index, msg)
        return callback

    def _on_image(self, index, msg):
        if (self.lazy_publish
                and self._publishers[index].get_subscription_count() == 0):
            return
        try:
            depth_m = self._to_metres(msg)
        except ValueError as exc:
            self._report_error(index, exc)
            return

        noisy = apply_depth_noise(
            depth_m,
            base_sigma_m=self.base_sigma_m,
            relative_sigma=self.relative_sigma,
            dropout_probability=self.dropout_probability,
            range_dropout_probability=self.range_dropout_probability,
            outlier_probability=self.outlier_probability,
            outlier_scale=self.outlier_scale,
            range_m=self.range_m,
            rng=self.rngs[index],
        )
        # Match the RealSense convention: non-finite samples are invalid.
        noisy = np.nan_to_num(
            noisy, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        self._publishers[index].publish(self._from_metres(msg, noisy))

    def _to_metres(self, msg):
        expected = msg.width * msg.height
        if msg.encoding == '16UC1':
            raw = np.frombuffer(memoryview(msg.data), dtype=np.uint16)
            if raw.size != expected:
                raise ValueError(
                    f'depth buffer has {raw.size} samples, expected '
                    f'{expected}')
            return (raw.reshape(msg.height, msg.width).astype(np.float32)
                    / self.millimetres_per_unit)
        if msg.encoding == '32FC1':
            raw = np.frombuffer(memoryview(msg.data), dtype=np.float32)
            if raw.size != expected:
                raise ValueError(
                    f'depth buffer has {raw.size} samples, expected '
                    f'{expected}')
            return raw.reshape(msg.height, msg.width).copy()
        raise ValueError(
            f'unsupported depth encoding {msg.encoding!r}; expected '
            '16UC1 or 32FC1')

    def _from_metres(self, msg, depth_m):
        out = Image()
        out.header = msg.header
        out.height = msg.height
        out.width = msg.width
        out.encoding = msg.encoding
        out.is_bigendian = 0
        if msg.encoding == '16UC1':
            millimetres = np.clip(
                np.rint(depth_m * self.millimetres_per_unit),
                0.0, 65535.0).astype(np.uint16)
            out.step = msg.width * 2
            out.data = array.array('B', millimetres.tobytes())
        else:
            out.step = msg.width * 4
            out.data = array.array('B',
                                   depth_m.astype(np.float32).tobytes())
        return out

    def _report_error(self, index, exc):
        if index not in self._logged_errors:
            self._logged_errors.add(index)
            self.get_logger().error(
                f'{self.input_topics[index]}: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = DepthNoiseNode()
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
