"""Check the mixer and the tilt allocation against the CAD geometry.

The vectors below are the ones written into ``auv_hybrid.scn``, in the
Stonefish body frame (x forward, y starboard, **z down**), so that the thrust
directions can be recomputed and the resulting wrench checked.  The
allocator's joint angles are in that same frame, which is what makes this a
real end-to-end check of the signs.
"""

import math

import numpy as np
import pytest

from auv_control.allocation import TILT_SIGN, allocate, make_continuous

# Joint axes (outward horizontal arm through the hinge).
AXES = np.array([
    [0.7321, -0.6811, 0.0121],
    [0.7321, 0.6811, 0.0121],
    [-0.7321, 0.6811, 0.0121],
    [-0.7321, -0.6811, 0.0121],
])
AXES /= np.linalg.norm(AXES, axis=1)[:, None]

# Duct axis at joint angle 0 (area-weighted mesh normals).
THRUST = np.array([
    [0.6988, 0.7034, -0.1299],
    [0.6988, -0.7034, -0.1301],
    [0.6988, 0.7034, 0.1299],
    [0.6988, -0.7034, 0.1301],
])

# Duct centres relative to the body origin.
CENTRES = np.array([
    [0.1910, -0.1380, -0.0043],
    [0.1910, 0.1380, -0.0043],
    [-0.1909, 0.1380, -0.0043],
    [-0.1909, -0.1380, -0.0043],
])

UP = np.array([0.0, 0.0, -1.0])     # body z points down


def rotate(v, axis, angle):
    """Rodrigues rotation of v about a unit axis."""
    return (v * math.cos(angle)
            + np.cross(axis, v) * math.sin(angle)
            + axis * np.dot(axis, v) * (1.0 - math.cos(angle)))


def wrench(surge=0.0, sway=0.0, heave=0.0, yaw=0.0, roll=0.0, pitch=0.0,
           roll_pitch_gain=0.5):
    commands, angles = allocate(surge, sway, heave, yaw, roll, pitch,
                                roll_pitch_gain)
    force = np.zeros(3)
    torque = np.zeros(3)
    for cmd, angle, axis, t, r in zip(commands, angles, AXES, THRUST, CENTRES):
        f = rotate(t, axis, angle) * cmd
        force += f
        torque += np.cross(r, f)
    return np.array(commands), np.array(angles), force, torque


def test_zero_command():
    commands, angles = allocate(0.0, 0.0, 0.0, 0.0)
    assert commands == pytest.approx([0.0] * 4)
    assert angles == pytest.approx([0.0] * 4)


def test_pure_surge_is_all_forward():
    # All four ducts already point forward at the CAD pose.
    commands, angles = allocate(0.5, 0.0, 0.0, 0.0)
    assert commands == pytest.approx([0.5] * 4)
    assert angles == pytest.approx([0.0] * 4)
    _, _, force, torque = wrench(surge=0.5)
    assert force[0] > 0.0
    assert force[1] == pytest.approx(0.0, abs=1e-6)
    assert torque[2] == pytest.approx(0.0, abs=1e-3)


def test_pure_sway_left():
    # REP-103 sway is left-positive, the units are numbered starboard-positive.
    commands, angles = allocate(0.0, 0.5, 0.0, 0.0)
    assert commands == pytest.approx([-0.5, 0.5, -0.5, 0.5])
    assert angles == pytest.approx([0.0] * 4)
    _, _, force, torque = wrench(sway=0.5)
    assert force[1] < 0.0                    # body y is starboard: left force
    assert force[0] == pytest.approx(0.0, abs=1e-6)
    assert torque[2] == pytest.approx(0.0, abs=1e-3)


def test_pure_yaw_ccw():
    commands, angles = allocate(0.0, 0.0, 0.0, 0.4)
    assert commands == pytest.approx([-0.4, 0.4, 0.4, -0.4])
    assert angles == pytest.approx([0.0] * 4)
    _, _, force, torque = wrench(yaw=0.4)
    assert torque[2] < 0.0                   # z down: negative = counter-clockwise
    assert force[0] == pytest.approx(0.0, abs=1e-6)


def test_pure_heave_up():
    commands, angles = allocate(0.0, 0.0, 0.3, 0.0)
    assert commands == pytest.approx([0.3] * 4)
    # T1/T4 tilt up with a negative joint angle, T2/T3 with a positive one.
    assert angles == pytest.approx([-0.5 * math.pi, 0.5 * math.pi,
                                    0.5 * math.pi, -0.5 * math.pi])
    _, _, force, _ = wrench(heave=0.3)
    assert force[2] < -1.0                   # body z down: all thrust is up
    # The ducts are canted 7.5 deg, so a pure heave leaves a 2 % residual
    # side force; it alternates bow/stern and cancels in the yaw moment.
    assert force[0] == pytest.approx(0.0, abs=0.05)
    assert force[1] == pytest.approx(0.0, abs=0.05)


def test_heave_down_mirrors_heave_up():
    up_commands, up_angles = allocate(0.0, 0.0, 0.5, 0.0)
    down_commands, down_angles = allocate(0.0, 0.0, -0.5, 0.0)
    assert down_commands == pytest.approx(up_commands)
    assert down_angles == pytest.approx([-a for a in up_angles])
    _, _, force, _ = wrench(heave=-0.5)
    assert force[2] > 0.0                    # pushes down


def test_combined_surge_and_heave_keeps_direction():
    commands, angles = allocate(0.5, 0.0, 0.5, 0.0)
    # 45 deg up, shared by all four units.
    assert angles == pytest.approx([TILT_SIGN[i] * 0.25 * math.pi
                                    for i in range(4)])
    assert commands == pytest.approx([math.hypot(0.5, 0.5)] * 4)
    _, _, force, _ = wrench(surge=0.5, heave=0.5)
    # The force points about 45 deg up and forward (the 7.5 deg duct cant
    # makes it a little steeper), with no lateral component.
    assert math.degrees(math.atan2(-force[2], force[0])) == pytest.approx(
        45.0, abs=15.0)
    assert force[0] > 0.0 and force[2] < 0.0
    assert force[1] == pytest.approx(0.0, abs=1e-6)


def test_pure_roll_pushes_the_starboard_side_down():
    _, _, force, torque = wrench(roll=0.5)
    # Vertical forces cancel (the differential sums to zero), leaving a pure
    # positive roll moment: about +x (forward), starboard side down.
    assert force[2] == pytest.approx(0.0, abs=0.05)
    assert torque[0] > 0.05
    assert torque[1] == pytest.approx(0.0, abs=0.02)
    assert torque[2] == pytest.approx(0.0, abs=0.02)


def test_pure_pitch_raises_the_bow():
    _, _, force, torque = wrench(pitch=0.5)
    assert force[2] == pytest.approx(0.0, abs=0.05)
    # Positive pitch is about +y (starboard), nose up.
    assert torque[1] > 0.02
    assert torque[0] == pytest.approx(0.0, abs=0.02)
    assert torque[2] == pytest.approx(0.0, abs=0.02)


def test_roll_and_pitch_are_independent():
    _, _, _, roll_only = wrench(roll=0.5)
    _, _, _, pitch_only = wrench(pitch=0.5)
    _, _, _, both = wrench(roll=0.5, pitch=0.5)
    assert both[0] == pytest.approx(roll_only[0], rel=0.05)
    assert both[1] == pytest.approx(pitch_only[1], rel=0.05)


def test_roll_pitch_does_not_change_the_heave_force():
    _, _, force, _ = wrench(heave=0.4)
    _, _, force_rp, _ = wrench(heave=0.4, roll=0.2, pitch=0.2)
    assert force_rp[2] == pytest.approx(force[2], rel=0.05)


def test_roll_pitch_gain_scales_the_moment():
    _, _, _, small = wrench(roll=0.4, roll_pitch_gain=0.25)
    _, _, _, large = wrench(roll=0.4, roll_pitch_gain=0.5)
    assert large[0] == pytest.approx(2.0 * small[0], rel=0.05)


def test_saturation_scales_every_channel():
    surge, sway, heave = 0.8, 0.4, 0.5
    # Horizontal components (surge - sway, surge + sway) with a common
    # vertical component; the largest unit sets the scale.
    peak = math.hypot(surge + sway, heave)
    commands, _ = allocate(surge, sway, heave, 0.0)
    assert max(abs(c) for c in commands) == pytest.approx(1.0)
    assert commands == pytest.approx([
        math.hypot(surge - sway, heave) / peak, 1.0,
        math.hypot(surge - sway, heave) / peak, 1.0])
    _, _, force, _ = wrench(surge=surge, sway=sway, heave=heave)
    assert force[0] > 0.0 and force[2] < 0.0


def unit_force(command, angle, axis, t):
    return rotate(t, axis, angle) * command


def test_continuous_keeps_the_thrust_vector():
    # Swinging a duct by pi and reversing its propeller is the same thrust.
    commands, angles = allocate(0.35, 0.0, -0.25, 0.05)
    for previous in ([0.0] * 4, angles):
        cont_commands, cont_angles = make_continuous(
            commands, angles, previous)
        for c, q, cc, qq, axis, t in zip(commands, angles, cont_commands,
                                         cont_angles, AXES, THRUST):
            assert np.allclose(unit_force(c, q, axis, t),
                               unit_force(cc, qq, axis, t), atol=1e-6)


def test_station_keeping_holds_the_ducts_still():
    # A tiny yaw correction flips the sign of the lateral component every
    # control period.  Restricting the allocator to the nearest of the two
    # equivalent solutions keeps the ducts vertical instead of swinging them
    # 180 deg back and forth.
    previous = [0.0] * 4
    for yaw in (0.01, -0.01, 0.01, -0.01, 0.0, 0.01):
        commands, angles = make_continuous(
            *allocate(0.0, 0.0, -0.30, yaw), previous)
        previous = angles
        assert min(abs(a) for a in angles) > 1.45
        # Both representations must still produce a downward force.
        for c, q, axis, t in zip(commands, angles, AXES, THRUST):
            assert unit_force(c, q, axis, t)[2] > 0.0


def test_continuous_reverses_the_propeller_instead_of_the_duct():
    up = [math.pi / 2 * s for s in TILT_SIGN]
    commands, angles = make_continuous(*allocate(0.0, 0.0, -0.30, 0.0), up)
    assert angles == pytest.approx(up)          # ducts stay where they are
    assert commands == pytest.approx([-0.30] * 4)   # propellers reversed


def test_continuous_clamps_a_near_vertical_duct_instead_of_swinging_it():
    # With a small lateral component the two solutions sit just inside the
    # +/-pi/2 stop, and the half-turn equivalent lands a few degrees outside
    # it.  Clamping it there costs a few degrees of thrust direction but keeps
    # the duct still; rejecting it swings the duct 180 deg.
    previous = [1.36] * 4
    commands, angles = make_continuous(*allocate(0.0, 0.0, 0.094, -0.03),
                                       previous)
    for i, (c, q, axis, t) in enumerate(zip(commands, angles, AXES, THRUST)):
        assert abs(q - previous[i]) < 0.3
        # Still mostly an upward force, with a small lateral leak.
        assert unit_force(c, q, axis, t)[2] < 0.0


def test_continuous_respects_the_joint_limits():
    commands, angles = allocate(0.0, 0.0, 0.4, 0.0)
    for previous in ([0.0] * 4, [math.pi / 2] * 4, [-math.pi / 2] * 4):
        _, cont_angles = make_continuous(commands, angles, previous)
        assert all(abs(a) <= math.pi / 2 + 1e-9 for a in cont_angles)
