#!/usr/bin/env python3
"""Inject underwater acquisition effects into simulated optical images.

Subscribes to clean camera images and republishes degraded copies, leaving
the originals untouched.  The default input is the raw Stonefish D456 colour
stream (the same source the simulator and bridge use):

    /stonefish_ros2/GIRONA500/d456/color/image_color        (clean, rgb8)
        -> /stonefish_ros2/GIRONA500/d456/color/image_color_noisy

The degradation chain is: optional turbidity blur -> optional marine-snow
particles -> Gaussian read noise + signal-dependent shot noise.  Any
mono8/rgb8/bgr8/rgba8/bgra8 ``sensor_msgs/Image`` works; pass a
comma-separated list of topics in ``input_topics`` to degrade several streams
(e.g. colour plus both IR images) with one node.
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
from .noise_models import (add_gaussian_noise, add_marine_snow,
                           turbidity_blur)


class ImageNoiseNode(Node):
    """Republish camera images with underwater/sensor degradation."""

    def __init__(self):
        super().__init__('image_noise_node')

        self.declare_parameter(
            'input_topics',
            '/stonefish_ros2/GIRONA500/d456/color/image_color')
        self.declare_parameter('output_topics', '')
        self.declare_parameter('output_suffix', '_noisy')

        # Gaussian read noise in 8-bit levels; ``signal_dependent_sigma`` is
        # an optional shot-noise-like term, standard deviation
        # ``signal_dependent_sigma * sqrt(signal)``.  Zero disables it.
        self.declare_parameter('gaussian_sigma', 6.0)
        self.declare_parameter('signal_dependent_sigma', 0.0)
        # Turbidity: Gaussian PSF blur in pixels.  Stonefish already renders
        # scattering, so keep this at 0 unless the water should look murkier.
        self.declare_parameter('turbidity_blur_sigma', 0.0)
        # Suspended particles ("marine snow"): blobs per frame and their
        # radius/brightness.  Zero disables the effect.
        self.declare_parameter('marine_snow_count', 0)
        self.declare_parameter('marine_snow_radius_px', 1.2)
        self.declare_parameter('marine_snow_brightness', 70.0)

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

        self.gaussian_sigma = float(
            self.get_parameter('gaussian_sigma').value)
        self.signal_dependent_sigma = float(
            self.get_parameter('signal_dependent_sigma').value)
        self.turbidity_blur_sigma = float(
            self.get_parameter('turbidity_blur_sigma').value)
        self.marine_snow_count = int(
            self.get_parameter('marine_snow_count').value)
        self.marine_snow_radius_px = float(
            self.get_parameter('marine_snow_radius_px').value)
        self.marine_snow_brightness = float(
            self.get_parameter('marine_snow_brightness').value)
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
            f'Optical noise: {len(self.input_topics)} stream(s), '
            f'Gaussian sigma={self.gaussian_sigma} (8-bit levels), '
            f'shot-noise sigma={self.signal_dependent_sigma}, '
            f'turbidity blur={self.turbidity_blur_sigma} px, '
            f'marine snow={self.marine_snow_count} particles')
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
            pixels = image_to_numpy(msg)
        except ValueError as exc:
            self._report_error(index, exc)
            return

        # Optical path first (turbidity blur), then in-scene particles, and
        # finally the sensor's own read/shot noise.
        noisy = turbidity_blur(pixels, self.turbidity_blur_sigma)
        noisy = add_marine_snow(
            noisy,
            count=self.marine_snow_count,
            radius_px=self.marine_snow_radius_px,
            brightness=self.marine_snow_brightness,
            rng=self.rngs[index],
        )
        noisy = add_gaussian_noise(
            noisy,
            sigma=self.gaussian_sigma,
            signal_dependent_sigma=self.signal_dependent_sigma,
            rng=self.rngs[index],
        )
        self._publishers[index].publish(numpy_to_image(msg, noisy))

    def _report_error(self, index, exc):
        if index not in self._logged_errors:
            self._logged_errors.add(index)
            self.get_logger().error(
                f'{self.input_topics[index]}: {exc}')


def main(args=None):
    rclpy.init(args=args)
    node = ImageNoiseNode()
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
