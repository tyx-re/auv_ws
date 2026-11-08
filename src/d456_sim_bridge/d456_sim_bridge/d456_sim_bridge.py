#!/usr/bin/env python3
"""Emulate the realsense-ros interface of an Intel RealSense D456.

The Stonefish scenario ``auv_hybrid.scn`` renders the D456 sensor suite as
separate sensors (colour, depth, two IR stand-ins and an IMU).  This node
subscribes to those raw Stonefish topics and republishes them with the
topic names, message formats and TF tree that ``realsense2_camera`` (the ROS
wrapper around the RealSense SDK) produces for the real camera:

    /camera/color/image_raw            rgb8
    /camera/color/camera_info
    /camera/depth/image_rect_raw       16UC1 [mm]
    /camera/depth/camera_info
    /camera/infra1/image_rect_raw      mono8
    /camera/infra1/camera_info
    /camera/infra2/image_rect_raw      mono8
    /camera/infra2/camera_info
    /camera/imu                        sensor_msgs/Imu

plus the static transforms parent -> camera_link -> *_frame -> *_optical_frame.

The RealSense SDK itself cannot be attached to a running Stonefish process
(realsense-ros only accepts USB devices or rosbag playback), so the SDK is
not involved here: this node reproduces the SDK's ROS interface instead.
"""

import array
import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import CameraInfo, Image, Imu
from tf2_ros import StaticTransformBroadcaster

try:  # OpenCV is installed with vision_opencv; the numpy path is a fallback.
    import cv2
except ImportError:  # pragma: no cover - depends on the host installation
    cv2 = None

# Rotation from the ROS optical convention (x right, y down, z forward) to
# the realsense-ros *_frame convention (x forward, y left, z up).
OPTICAL_RPY = (-math.pi / 2.0, 0.0, -math.pi / 2.0)


def rpy_to_matrix(roll, pitch, yaw):
    """Return the rotation matrix for fixed-axis roll/pitch/yaw."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def matrix_to_quaternion(m):
    """Return (x, y, z, w) for an orthonormal rotation matrix."""
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm == 0.0:
        return (0.0, 0.0, 0.0, 1.0)
    return (x / norm, y / norm, z / norm, w / norm)


def make_transform(parent, child, xyz, quat):
    t = TransformStamped()
    t.header.frame_id = parent
    t.child_frame_id = child
    t.transform.translation.x = float(xyz[0])
    t.transform.translation.y = float(xyz[1])
    t.transform.translation.z = float(xyz[2])
    t.transform.rotation.x = float(quat[0])
    t.transform.rotation.y = float(quat[1])
    t.transform.rotation.z = float(quat[2])
    t.transform.rotation.w = float(quat[3])
    return t


def depth_to_uint16(msg, frame_id, depth_scale=1000.0):
    """Convert a Stonefish 32FC1 depth image [m] to a RealSense Z16 [mm] image.

    Stonefish writes 0 for pixels with no valid return; anything non-finite or
    non-positive is mapped to 0 as well, matching the RealSense convention.
    """
    if msg.encoding != '32FC1':
        raise ValueError(
            f'expected a 32FC1 depth image, got {msg.encoding!r}')
    depth = np.frombuffer(memoryview(msg.data), dtype=np.float32)
    expected = msg.width * msg.height
    if depth.size != expected:
        raise ValueError(
            f'depth buffer has {depth.size} samples, expected {expected}')

    depth = depth.reshape(msg.height, msg.width)
    millimetres = np.nan_to_num(
        depth, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(millimetres, 0.0, 65535.0 / depth_scale, out=millimetres)
    millimetres *= depth_scale

    out = Image()
    out.header = msg.header
    out.header.frame_id = frame_id
    out.height = msg.height
    out.width = msg.width
    out.encoding = '16UC1'
    out.is_bigendian = 0
    out.step = msg.width * 2
    # Assigning ``bytes`` to a uint8[] field makes rclpy convert the buffer
    # element by element (~80 ms per megabyte); an array.array is stored as
    # is, which keeps the conversion at a few milliseconds.
    out.data = array.array('B', millimetres.astype(np.uint16).tobytes())
    return out


def color_to_mono(msg, frame_id):
    """Convert an rgb8/bgr8 colour image to the mono8 IR stream format."""
    channels = 3
    if msg.encoding not in ('rgb8', 'bgr8'):
        raise ValueError(
            f'expected an rgb8 or bgr8 image, got {msg.encoding!r}')
    pixels = np.frombuffer(memoryview(msg.data), dtype=np.uint8)
    expected = msg.width * msg.height * channels
    if pixels.size != expected:
        raise ValueError(
            f'image buffer has {pixels.size} bytes, expected {expected}')

    rgb = pixels.reshape(msg.height, msg.width, channels)
    if cv2 is not None:
        code = (cv2.COLOR_RGB2GRAY if msg.encoding == 'rgb8'
                else cv2.COLOR_BGR2GRAY)
        mono = cv2.cvtColor(rgb, code)
    else:
        if msg.encoding == 'bgr8':
            rgb = rgb[:, :, ::-1]
        # ITU-R BT.601 luma, matching the usual IR-to-preview conversion.
        mono = (rgb[:, :, 0].astype(np.uint16) * 77
                + rgb[:, :, 1].astype(np.uint16) * 150
                + rgb[:, :, 2].astype(np.uint16) * 29) >> 8

    out = Image()
    out.header = msg.header
    out.header.frame_id = frame_id
    out.height = msg.height
    out.width = msg.width
    out.encoding = 'mono8'
    out.is_bigendian = 0
    out.step = msg.width
    # array.array avoids rclpy's per-element bytes conversion (see above).
    out.data = array.array('B', mono.astype(np.uint8).tobytes())
    return out


def relabel_info(msg, frame_id):
    """Copy a CameraInfo message and give it the realsense-ros frame id."""
    out = CameraInfo()
    out.header = msg.header
    out.header.frame_id = frame_id
    out.height = msg.height
    out.width = msg.width
    out.distortion_model = msg.distortion_model
    out.d = msg.d
    out.k = msg.k
    out.r = msg.r
    out.p = msg.p
    out.binning_x = msg.binning_x
    out.binning_y = msg.binning_y
    out.roi = msg.roi
    return out


class D456SimBridge(Node):
    """Bridge Stonefish D456 sensors to the realsense-ros interface."""

    def __init__(self):
        super().__init__('d456_sim_bridge')

        self.declare_parameter('robot_name', 'GIRONA500')
        self.declare_parameter('stonefish_namespace', '/stonefish_ros2')
        self.declare_parameter('camera_name', 'camera')
        self.declare_parameter('parent_frame', '')
        self.declare_parameter('publish_static_tf', True)
        self.declare_parameter('lazy_publish', True)
        self.declare_parameter('threads', 4)
        self.declare_parameter('stats_period', 0.0)

        # Mounting of the D456 module in the vehicle body frame
        # (x forward, y starboard, z down), matching auv_hybrid.scn.
        self.declare_parameter('module_xyz', [0.186, -0.040, -0.015])
        self.declare_parameter('module_rpy', [1.48, 0.0, 1.5708])
        self.declare_parameter('stereo_baseline', 0.095)

        robot = self.get_parameter('robot_name').value
        ns = str(self.get_parameter('stonefish_namespace').value).rstrip('/')
        self.camera_name = str(self.get_parameter('camera_name').value)
        parent = str(self.get_parameter('parent_frame').value).strip()
        self.parent_frame = parent if parent else f'{robot}/Vehicle'
        self.publish_static_tf = bool(
            self.get_parameter('publish_static_tf').value)
        self.lazy_publish = bool(self.get_parameter('lazy_publish').value)
        self.threads = int(self.get_parameter('threads').value)

        module_xyz = [float(v) for v in self.get_parameter('module_xyz').value]
        module_rpy = [float(v) for v in self.get_parameter('module_rpy').value]
        baseline = float(self.get_parameter('stereo_baseline').value)
        self.module_xyz = module_xyz
        self.module_rpy = module_rpy
        self.baseline = baseline

        # Sensor poses in the vehicle body frame.  The left imager (IR1 and
        # the depth reference) sits half a baseline to port (-y); IR2 sits
        # half a baseline to starboard.  The colour sensor and the IMU sit on
        # the module centre line.
        self.sensor_xyz = {
            'color': module_xyz,
            'depth': [module_xyz[0], module_xyz[1] - baseline / 2.0,
                      module_xyz[2]],
            'infra1': [module_xyz[0], module_xyz[1] - baseline / 2.0,
                       module_xyz[2]],
            'infra2': [module_xyz[0], module_xyz[1] + baseline / 2.0,
                       module_xyz[2]],
            'imu': module_xyz,
        }

        prefix = f'{ns}/{robot}/d456'
        self.input_topics = {
            'color_image': f'{prefix}/color/image_color',
            'color_info': f'{prefix}/color/camera_info',
            'depth_image': f'{prefix}/depth/image_depth',
            'depth_info': f'{prefix}/depth/camera_info',
            'infra1_image': f'{prefix}/infra1/image_color',
            'infra1_info': f'{prefix}/infra1/camera_info',
            'infra2_image': f'{prefix}/infra2/image_color',
            'infra2_info': f'{prefix}/infra2/camera_info',
            'imu': f'{prefix}/imu',
        }

        cam = self.camera_name
        self.output_topics = {
            'color_image': f'/{cam}/color/image_raw',
            'color_info': f'/{cam}/color/camera_info',
            'depth_image': f'/{cam}/depth/image_rect_raw',
            'depth_info': f'/{cam}/depth/camera_info',
            'infra1_image': f'/{cam}/infra1/image_rect_raw',
            'infra1_info': f'/{cam}/infra1/camera_info',
            'infra2_image': f'/{cam}/infra2/image_rect_raw',
            'infra2_info': f'/{cam}/infra2/camera_info',
            'imu': f'/{cam}/imu',
        }

        self.frames = {
            'color': f'{cam}_color_optical_frame',
            'depth': f'{cam}_depth_optical_frame',
            'infra1': f'{cam}_infra1_optical_frame',
            'infra2': f'{cam}_infra2_optical_frame',
            'imu': f'{cam}_imu_optical_frame',
        }

        # Stonefish publishes the camera images with a reliable publisher.
        # A best-effort reader matches it but silently drops almost every
        # 1280x800 frame (~0.5 Hz measured), so match the publisher's
        # reliability on the image subscriptions.
        image_sub_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        info_sub_qos = qos_profile_sensor_data
        # Reliable output: best-effort delivery of these 1280x800 (3 MB)
        # frames drops most messages even to a local C++ subscriber
        # (measured ~1.5 Hz out of 8 Hz). Downstream nodes such as YOLO
        # must subscribe with image_reliability: 1 (RELIABLE).
        image_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        # Published camera_info is reliable, as in realsense-ros, so both
        # reliable and best-effort subscribers receive it.
        info_pub_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )
        imu_qos = qos_profile_sensor_data

        self.color_pub = self.create_publisher(
            Image, self.output_topics['color_image'], image_qos)
        self.color_info_pub = self.create_publisher(
            CameraInfo, self.output_topics['color_info'], info_pub_qos)
        self.depth_pub = self.create_publisher(
            Image, self.output_topics['depth_image'], image_qos)
        self.depth_info_pub = self.create_publisher(
            CameraInfo, self.output_topics['depth_info'], info_pub_qos)
        self.infra1_pub = self.create_publisher(
            Image, self.output_topics['infra1_image'], image_qos)
        self.infra1_info_pub = self.create_publisher(
            CameraInfo, self.output_topics['infra1_info'], info_pub_qos)
        self.infra2_pub = self.create_publisher(
            Image, self.output_topics['infra2_image'], image_qos)
        self.infra2_info_pub = self.create_publisher(
            CameraInfo, self.output_topics['infra2_info'], info_pub_qos)
        self.imu_pub = self.create_publisher(
            Imu, self.output_topics['imu'], imu_qos)

        # A reentrant callback group lets the multi-threaded executor run
        # the image callbacks of the five streams concurrently instead of
        # serialising them behind one another.
        self._group = ReentrantCallbackGroup()

        # Optional throughput diagnostics: received/published per stream.
        self.stats_period = float(self.get_parameter('stats_period').value)
        self._received = {key: 0 for key in self.output_topics}
        self._published = {key: 0 for key in self.output_topics}
        self._durations = {key: [0, 0.0, 0.0] for key in self.output_topics}
        if self.stats_period > 0.0:
            self.create_timer(self.stats_period, self._report_stats)

        self.create_subscription(
            Image, self.input_topics['color_image'],
            self._timed('color_image', self._on_color),
            image_sub_qos, callback_group=self._group)
        self.create_subscription(
            CameraInfo, self.input_topics['color_info'],
            self._on_color_info, info_sub_qos, callback_group=self._group)
        self.create_subscription(
            Image, self.input_topics['depth_image'],
            self._timed('depth_image', self._on_depth),
            image_sub_qos, callback_group=self._group)
        self.create_subscription(
            CameraInfo, self.input_topics['depth_info'],
            self._on_depth_info, info_sub_qos, callback_group=self._group)
        self.create_subscription(
            Image, self.input_topics['infra1_image'],
            self._timed('infra1_image', self._on_infra1),
            image_sub_qos, callback_group=self._group)
        self.create_subscription(
            CameraInfo, self.input_topics['infra1_info'],
            self._on_infra1_info, info_sub_qos, callback_group=self._group)
        self.create_subscription(
            Image, self.input_topics['infra2_image'],
            self._timed('infra2_image', self._on_infra2),
            image_sub_qos, callback_group=self._group)
        self.create_subscription(
            CameraInfo, self.input_topics['infra2_info'],
            self._on_infra2_info, info_sub_qos, callback_group=self._group)
        self.create_subscription(
            Imu, self.input_topics['imu'], self._on_imu,
            imu_qos, callback_group=self._group)

        self._logged_errors = set()

        if self.publish_static_tf:
            self._broadcast_static_tf()

        self.get_logger().info(
            f'D456 emulation: {ns}/{robot}/d456 -> /{cam} '
            '(realsense-ros interface)')
        for key, topic in self.output_topics.items():
            self.get_logger().info(f'  {key:<12} {topic}')

    # -- subscriptions ---------------------------------------------------

    def _wanted(self, publisher):
        """Return True when the output has subscribers or lazy mode is off."""
        return (not self.lazy_publish
                or publisher.get_subscription_count() > 0)

    def _timed(self, key, callback):
        """Wrap an image callback so stats can report its mean duration."""
        if self.stats_period <= 0.0:
            return callback

        def wrapped(msg):
            started = time.perf_counter()
            cpu_started = time.thread_time()
            try:
                callback(msg)
            finally:
                samples = self._durations[key]
                samples[0] += 1
                samples[1] += time.perf_counter() - started
                samples[2] += time.thread_time() - cpu_started

        return wrapped

    def _count(self, counters, key):
        if self.stats_period > 0.0:
            counters[key] += 1

    def _on_color(self, msg):
        self._count(self._received, 'color_image')
        if not self._wanted(self.color_pub):
            return
        msg.header.frame_id = self.frames['color']
        self.color_pub.publish(msg)
        self._count(self._published, 'color_image')

    def _on_color_info(self, msg):
        self._count(self._received, 'color_info')
        if not self._wanted(self.color_info_pub):
            return
        self.color_info_pub.publish(relabel_info(msg, self.frames['color']))
        self._count(self._published, 'color_info')

    def _on_depth(self, msg):
        self._count(self._received, 'depth_image')
        if not self._wanted(self.depth_pub):
            return
        try:
            out = depth_to_uint16(msg, self.frames['depth'])
        except ValueError as exc:
            self._report_error('depth', exc)
            return
        self.depth_pub.publish(out)
        self._count(self._published, 'depth_image')

    def _on_depth_info(self, msg):
        self._count(self._received, 'depth_info')
        if not self._wanted(self.depth_info_pub):
            return
        self.depth_info_pub.publish(relabel_info(msg, self.frames['depth']))
        self._count(self._published, 'depth_info')

    def _on_infra1(self, msg):
        self._count(self._received, 'infra1_image')
        if not self._wanted(self.infra1_pub):
            return
        try:
            out = color_to_mono(msg, self.frames['infra1'])
        except ValueError as exc:
            self._report_error('infra1', exc)
            return
        self.infra1_pub.publish(out)
        self._count(self._published, 'infra1_image')

    def _on_infra1_info(self, msg):
        self._count(self._received, 'infra1_info')
        if not self._wanted(self.infra1_info_pub):
            return
        self.infra1_info_pub.publish(relabel_info(msg, self.frames['infra1']))
        self._count(self._published, 'infra1_info')

    def _on_infra2(self, msg):
        self._count(self._received, 'infra2_image')
        if not self._wanted(self.infra2_pub):
            return
        try:
            out = color_to_mono(msg, self.frames['infra2'])
        except ValueError as exc:
            self._report_error('infra2', exc)
            return
        self.infra2_pub.publish(out)
        self._count(self._published, 'infra2_image')

    def _on_infra2_info(self, msg):
        self._count(self._received, 'infra2_info')
        if not self._wanted(self.infra2_info_pub):
            return
        self.infra2_info_pub.publish(relabel_info(msg, self.frames['infra2']))
        self._count(self._published, 'infra2_info')

    def _on_imu(self, msg):
        self._count(self._received, 'imu')
        if not self._wanted(self.imu_pub):
            return
        msg.header.frame_id = self.frames['imu']
        self.imu_pub.publish(msg)
        self._count(self._published, 'imu')

    def _report_stats(self):
        period = self.stats_period
        parts = []
        for key in self.output_topics:
            rx = self._received[key] / period
            tx = self._published[key] / period
            part = f'{key}: rx {rx:.1f} Hz tx {tx:.1f} Hz'
            samples, total, cpu_total = self._durations[key]
            if samples:
                part += (f' cb {total / samples * 1e3:.1f} ms'
                         f' cpu {cpu_total / samples * 1e3:.1f} ms')
            parts.append(part)
            self._received[key] = 0
            self._published[key] = 0
            self._durations[key] = [0, 0.0, 0.0]
        self.get_logger().info(' | '.join(parts))

    def _report_error(self, stream, exc):
        # Log once per stream so a persistent format problem does not flood
        # the console at 30 Hz.
        if stream not in self._logged_errors:
            self._logged_errors.add(stream)
            self.get_logger().error(f'{stream}: {exc}')

    # -- static transforms -----------------------------------------------

    def _broadcast_static_tf(self):
        cam = self.camera_name
        r_base_optical = rpy_to_matrix(*self.module_rpy)
        r_link_optical = rpy_to_matrix(*OPTICAL_RPY)
        # realsense-ros defines camera_link as x forward, y left, z up.
        r_base_link = r_base_optical @ r_link_optical.T
        q_link = matrix_to_quaternion(r_base_link)
        q_optical = matrix_to_quaternion(r_link_optical)

        transforms = [
            make_transform(
                self.parent_frame, f'{cam}_link', self.module_xyz, q_link),
        ]

        for sensor in ('color', 'depth', 'infra1', 'infra2'):
            p_sensor = np.array(self.sensor_xyz[sensor], dtype=float)
            translation = r_base_link.T @ (p_sensor - np.array(
                self.module_xyz, dtype=float))
            transforms.append(make_transform(
                f'{cam}_link', f'{cam}_{sensor}_frame',
                translation, (0.0, 0.0, 0.0, 1.0)))
            transforms.append(make_transform(
                f'{cam}_{sensor}_frame', self.frames[sensor],
                (0.0, 0.0, 0.0), q_optical))

        # realsense-ros attaches the IMU optical frame directly to camera_link.
        p_imu = np.array(self.sensor_xyz['imu'], dtype=float)
        imu_translation = r_base_link.T @ (p_imu - np.array(
            self.module_xyz, dtype=float))
        transforms.append(make_transform(
            f'{cam}_link', self.frames['imu'], imu_translation, q_optical))

        stamp = self.get_clock().now().to_msg()
        for transform in transforms:
            transform.header.stamp = stamp

        self._static_broadcaster = StaticTransformBroadcaster(self)
        self._static_broadcaster.sendTransform(transforms)
        self.get_logger().info(
            f'Static TF rooted at {self.parent_frame} published '
            f'({len(transforms)} transforms)')


def main(args=None):
    rclpy.init(args=args)
    node = D456SimBridge()
    executor = MultiThreadedExecutor(num_threads=max(1, node.threads))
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
