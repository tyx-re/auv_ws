#!/usr/bin/env python3
"""Inject realistic acoustic noise into Stonefish sonar imagery.

Subscribes to the raw (clean) sonar images published by stonefish_ros2 and
republishes degraded copies, leaving the originals untouched:

    /stonefish_ros2/<robot>/<sonar>/image        (clean, mono8)
        -> /stonefish_ros2/<robot>/<sonar>/image_noisy
        -> /stonefish_ros2/<robot>/<sonar>/display_noisy   (rgb8)

The degradation is multiplicative Gamma speckle (exponential for a single
look) plus additive Rayleigh reverberation.  See ``noise_models`` for the
signal model and the parameter descriptions printed by ``--ros-args --help``.

The node is a transparent proxy: header, frame_id and dimensions are copied,
so downstream TF and vision code keeps working after switching the input
topic to the noisy variant.
"""

import zlib

import numpy as np
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (HistoryPolicy, QoSProfile, ReliabilityPolicy)

from sensor_msgs.msg import Image

from .image_utils import image_to_numpy, numpy_to_image, split_csv
from .noise_models import apply_sonar_noise, greenblue_colormap


class SonarNoiseNode(Node):
    """Republish Stonefish sonar images with speckle and Rayleigh clutter."""

    def __init__(self):
        super().__init__('sonar_noise_node')

        self.declare_parameter('stonefish_namespace', '/stonefish_ros2')
        self.declare_parameter('robot_name', 'GIRONA500')
        self.declare_parameter('sonars', 'fls,sss,msis')
        self.declare_parameter('input_topics', '')
        self.declare_parameter('output_suffix', '_noisy')

        # Acoustic degradation.  Intensities are normalised to [0, 1].
        self.declare_parameter('speckle_looks', 4.0)
        self.declare_parameter('speckle_amount', 1.0)
        self.declare_parameter('speckle_correlation_px', 0.0)
        self.declare_parameter('rayleigh_sigma', 0.03)
        self.declare_parameter('rayleigh_amount', 1.0)

        self.declare_parameter('publish_display', True)
        self.declare_parameter('lazy_publish', True)
        self.declare_parameter('seed', 0)
        self.declare_parameter('threads', 2)
        self.declare_parameter('qos_depth', 5)

        namespace = str(
            self.get_parameter('stonefish_namespace').value).rstrip('/')
        robot = str(self.get_parameter('robot_name').value)
        sonars = split_csv(self.get_parameter('sonars').value)
        override = split_csv(self.get_parameter('input_topics').value)
        self.input_topics = override or [
            f'{namespace}/{robot}/{name}/image' for name in sonars
        ]
        if not self.input_topics:
            raise RuntimeError(
                'no sonar topics configured: set sonars or input_topics')

        suffix = str(self.get_parameter('output_suffix').value)
        self.output_topics = [topic + suffix for topic in self.input_topics]
        self.display_topics = [self._display_topic(topic)
                               for topic in self.input_topics]

        # Cache the degradation parameters; get_parameter() in a 10 Hz
        # callback would add needless overhead.
        self.speckle_looks = float(
            self.get_parameter('speckle_looks').value)
        self.speckle_amount = float(
            self.get_parameter('speckle_amount').value)
        self.speckle_correlation_px = float(
            self.get_parameter('speckle_correlation_px').value)
        self.rayleigh_sigma = float(
            self.get_parameter('rayleigh_sigma').value)
        self.rayleigh_amount = float(
            self.get_parameter('rayleigh_amount').value)
        self.publish_display = bool(
            self.get_parameter('publish_display').value)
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
        self.image_pubs = []
        self.display_pubs = []
        self._subscriptions = []
        self._logged_errors = set()

        for index, topic in enumerate(self.input_topics):
            self.image_pubs.append(self.create_publisher(
                Image, self.output_topics[index], qos))
            self.display_pubs.append(self.create_publisher(
                Image, self.display_topics[index], qos))
            self._subscriptions.append(self.create_subscription(
                Image, topic, self._make_callback(index), qos,
                callback_group=self._group))

        self.get_logger().info(
            f'Sonar noise: {len(self.input_topics)} stream(s), '
            f'speckle L={self.speckle_looks} (amount '
            f'{self.speckle_amount}), Rayleigh sigma={self.rayleigh_sigma} '
            f'(amount {self.rayleigh_amount})')
        for clean, noisy, display in zip(
                self.input_topics, self.output_topics, self.display_topics):
            self.get_logger().info(f'  {clean}')
            self.get_logger().info(f'    -> {noisy}')
            if self.publish_display:
                self.get_logger().info(f'    -> {display}')

    def _display_topic(self, input_topic):
        """Derive a sibling display topic from Stonefish's /image topic."""
        if input_topic.endswith('/image'):
            return input_topic[:-len('/image')] + '/display_noisy'
        return input_topic + '_noisy/display'

    def _make_callback(self, index):
        def callback(msg):
            self._on_image(index, msg)
        return callback

    def _wanted(self, index):
        if not self.lazy_publish:
            return True
        return self.image_pubs[index].get_subscription_count() > 0

    def _on_image(self, index, msg):
        if not self._wanted(index) and not self._display_wanted(index):
            return
        try:
            pixels = image_to_numpy(msg)
        except ValueError as exc:
            self._report_error(index, exc)
            return
        if msg.encoding != 'mono8':
            self._report_error(
                index, ValueError(
                    f'expected mono8 sonar data, got {msg.encoding!r}'))
            return

        noisy = apply_sonar_noise(
            pixels,
            speckle_looks=self.speckle_looks,
            speckle_amount=self.speckle_amount,
            speckle_correlation_px=self.speckle_correlation_px,
            rayleigh_sigma=self.rayleigh_sigma,
            rayleigh_amount=self.rayleigh_amount,
            rng=self.rngs[index],
        )
        self.image_pubs[index].publish(numpy_to_image(msg, noisy))

        if self.publish_display and self.display_pubs[
                index].get_subscription_count() > 0:
            display = greenblue_colormap(noisy)
            out = numpy_to_image(msg, display)
            out.encoding = 'rgb8'
            out.step = msg.width * 3
            self.display_pubs[index].publish(out)

    def _display_wanted(self, index):
        return (self.publish_display
                and self.display_pubs[index].get_subscription_count() > 0)

    def _report_error(self, index, exc):
        # Log once per stream so a persistent format problem does not flood
        # the console at the sonar frame rate.
        if index not in self._logged_errors:
            self._logged_errors.add(index)
            self.get_logger().error(
                f'{self.input_topics[index]}: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = SonarNoiseNode()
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
