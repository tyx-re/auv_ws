"""Unit tests for the D456 stream conversions and TF maths."""

import math

import numpy as np
import pytest
from sensor_msgs.msg import CameraInfo, Image

from d456_sim_bridge.d456_sim_bridge import (
    OPTICAL_RPY,
    color_to_mono,
    depth_to_uint16,
    matrix_to_quaternion,
    relabel_info,
    rpy_to_matrix,
)


def _image(width, height, encoding, payload):
    msg = Image()
    msg.width = width
    msg.height = height
    msg.encoding = encoding
    msg.step = len(payload) // height
    msg.data = payload
    return msg


def test_depth_conversion_to_millimetres():
    values = [0.0, 1.5, 6.0, float('inf')]
    msg = _image(2, 2, '32FC1',
                 np.array(values, dtype=np.float32).tobytes())
    out = depth_to_uint16(msg, 'camera_depth_optical_frame')
    assert out.encoding == '16UC1'
    assert out.step == 4
    assert out.header.frame_id == 'camera_depth_optical_frame'
    assert np.frombuffer(out.data, dtype=np.uint16).tolist() == [
        0, 1500, 6000, 0]


def test_depth_rejects_wrong_encoding():
    msg = _image(1, 1, '16UC1', b'\x00\x00')
    with pytest.raises(ValueError):
        depth_to_uint16(msg, 'frame')


def test_mono_conversion_rgb_and_bgr():
    white = bytes([255, 255, 255])
    red = bytes([255, 0, 0])
    out = color_to_mono(_image(2, 1, 'rgb8', white + red), 'f')
    assert out.encoding == 'mono8'
    assert out.step == 2
    assert np.frombuffer(out.data, dtype=np.uint8).tolist() == [255, 76]

    bgr_red = bytes([0, 0, 255])
    out = color_to_mono(_image(1, 1, 'bgr8', bgr_red), 'f')
    assert np.frombuffer(out.data, dtype=np.uint8).tolist() == [76]


def test_camera_info_is_relabelled():
    info = CameraInfo()
    info.header.frame_id = 'GIRONA500/d456_color'
    info.width = 1280
    info.height = 800
    info.k = [900.0, 0.0, 640.0, 0.0, 900.0, 400.0, 0.0, 0.0, 1.0]
    out = relabel_info(info, 'camera_color_optical_frame')
    assert out.header.frame_id == 'camera_color_optical_frame'
    assert out.width == 1280 and out.height == 800
    assert list(out.k) == list(info.k)


def test_optical_rotation_matches_ros_convention():
    r_link_optical = rpy_to_matrix(*OPTICAL_RPY)
    # x_optical -> -y_link, y_optical -> -z_link, z_optical -> x_link
    assert np.allclose(r_link_optical @ [1, 0, 0], [0, -1, 0])
    assert np.allclose(r_link_optical @ [0, 1, 0], [0, 0, -1])
    assert np.allclose(r_link_optical @ [0, 0, 1], [1, 0, 0])
    q = matrix_to_quaternion(r_link_optical)
    assert math.isclose(np.linalg.norm(q), 1.0)


def test_composed_transform_reproduces_sensor_pose():
    module_rpy = [1.48, 0.0, 1.5708]
    r_base_optical = rpy_to_matrix(*module_rpy)
    r_link_optical = rpy_to_matrix(*OPTICAL_RPY)
    r_base_link = r_base_optical @ r_link_optical.T

    # base -> link -> optical must return the optical pose from the scene.
    assert np.allclose(r_base_link @ r_link_optical, r_base_optical)

    # A depth camera half a baseline to port keeps the scene pose too.
    module_xyz = np.array([0.186, -0.040, -0.015])
    depth_xyz = np.array([0.186, -0.0875, -0.015])
    link_translation = r_base_link.T @ (depth_xyz - module_xyz)
    composed = module_xyz + r_base_link @ link_translation
    assert np.allclose(composed, depth_xyz)
