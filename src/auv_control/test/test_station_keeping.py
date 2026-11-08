"""Check the frame conventions of the station-keeping controller.

The Stonefish odometry is published in ``world_ned`` (x north, y east, z
down) with body velocities, while ``cmd_vel`` is REP-103 (x forward, y port,
z up).  These tests pin down the conversions between the two, which is where
a sign mistake would turn the hold into a runaway.
"""

import math

import pytest

from auv_control.station_keeping import (
    apply_deadband, body_to_twist, body_to_world, valid_odometry,
    world_to_body, wrap_angle, yaw_from_quaternion)


def quaternion_about_z(angle):
    return (0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0))


def test_identity_yaw():
    assert yaw_from_quaternion((0.0, 0.0, 0.0, 1.0)) == pytest.approx(0.0)


def test_yaw_about_down_axis():
    # Positive yaw in the NED frame turns from north towards east, i.e. to
    # starboard when looking from above.
    assert yaw_from_quaternion(
        quaternion_about_z(math.pi / 2.0)) == pytest.approx(math.pi / 2.0)


def test_world_body_rotation_round_trip():
    q = quaternion_about_z(0.7)
    vector = (1.0, -2.0, 0.5)
    assert body_to_world(
        q, world_to_body(q, vector)) == pytest.approx(vector)
    assert world_to_body(q, body_to_world(q, vector)) == pytest.approx(vector)


def test_world_to_body_at_quarter_turn():
    q = quaternion_about_z(math.pi / 2.0)
    # Body x points world +y, so world +x is body -y.
    assert body_to_world(q, (1.0, 0.0, 0.0)) == pytest.approx(
        (0.0, 1.0, 0.0))
    assert world_to_body(q, (1.0, 0.0, 0.0)) == pytest.approx(
        (0.0, -1.0, 0.0))


def test_reachable_target_ahead_is_forward():
    # No rotation: a target north of the vehicle gives a forward command.
    q = (0.0, 0.0, 0.0, 1.0)
    desired_world = (0.5, 0.0, 0.0)
    body = world_to_body(q, desired_world)
    twist = body_to_twist(body, 0.0)
    assert twist.linear.x == pytest.approx(0.5)
    assert twist.linear.y == pytest.approx(0.0)


def test_target_to_starboard_is_negative_sway():
    # World +y (east) is starboard; REP-103 sway is port-positive.
    q = (0.0, 0.0, 0.0, 1.0)
    twist = body_to_twist(world_to_body(q, (0.0, 0.3, 0.0)), 0.0)
    assert twist.linear.y == pytest.approx(-0.3)


def test_deeper_target_commands_up():
    # World +z is down; a target deeper than the vehicle must heave down,
    # which is REP-103 negative z.
    q = (0.0, 0.0, 0.0, 1.0)
    twist = body_to_twist(world_to_body(q, (0.0, 0.0, 0.2)), 0.0)
    assert twist.linear.z == pytest.approx(-0.2)


def test_yaw_rate_sign():
    # A positive yaw rate about the world down axis is a starboard turn, i.e.
    # clockwise from above and negative REP-103 yaw.
    twist = body_to_twist((0.0, 0.0, 0.0), 0.4)
    assert twist.angular.z == pytest.approx(-0.4)


def test_wrap_angle():
    assert wrap_angle(0.3) == pytest.approx(0.3)
    assert wrap_angle(3.0 * math.pi / 2.0) == pytest.approx(-math.pi / 2.0)
    assert wrap_angle(-3.0 * math.pi / 2.0) == pytest.approx(math.pi / 2.0)


def test_valid_odometry():
    position = (0.0, 0.0, 1.0)
    orientation = (0.0, 0.0, 0.0, 1.0)
    zeros = (0.0, 0.0, 0.0)
    assert valid_odometry(position, orientation, zeros, zeros)


def test_invalid_odometry_nan():
    zeros = (0.0, 0.0, 0.0)
    # What the simulator publishes before the scenario is running.
    assert not valid_odometry((math.nan, math.nan, math.nan),
                              (0.0, 0.0, 0.0, 0.0), zeros, zeros)
    assert not valid_odometry((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0),
                              (math.nan, 0.0, 0.0), zeros)
    # Null quaternion with finite fields is still not an attitude.
    assert not valid_odometry((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.0),
                              zeros, zeros)
    assert not valid_odometry((0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 0.2),
                              zeros, zeros)


def test_apply_deadband():
    assert apply_deadband(0.01, 0.02) == 0.0
    assert apply_deadband(-0.01, 0.02) == 0.0
    assert apply_deadband(0.03, 0.02) == pytest.approx(0.03)
    assert apply_deadband(-0.03, 0.02) == pytest.approx(-0.03)
