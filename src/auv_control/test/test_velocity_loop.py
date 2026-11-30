"""Check the frame conversion and the anti-windup of the velocity loop.

The loop sits between the pose controller and the thruster allocation, so a
sign mistake here would corrupt every command.  The odometry is body-frame
NED while ``cmd_vel`` is REP-103, hence the axis flip checked below.
"""

import pytest

from auv_control.velocity_loop import (
    CommandFilter, VelocityTracker, measured_twist)

LIMITS = (1.0, 0.5, 1.0, 1.0)


def test_measured_twist_ned_to_rep103():
    # Body NED: forward 0.4, starboard 0.2, down -0.1 (i.e. rising);
    # yaw rate about down 0.3 (turning to starboard).
    linear = (0.4, 0.2, -0.1)
    angular = (0.0, 0.0, 0.3)
    assert measured_twist(linear, angular, 'body_ned') == pytest.approx(
        (0.4, -0.2, 0.1, 0.0, 0.0, -0.3))


def test_measured_twist_angular_axes():
    # Roll is about the unchanged forward axis; pitch and yaw flip because
    # the starboard and down axes become port and up.
    linear = (0.0, 0.0, 0.0)
    angular = (0.2, 0.3, -0.4)
    result = measured_twist(linear, angular, 'body_ned')
    assert result[3:] == pytest.approx((0.2, -0.3, 0.4))


def test_measured_twist_rep103_passthrough():
    linear = (0.4, 0.2, -0.1)
    angular = (0.0, 0.0, 0.3)
    assert measured_twist(linear, angular, 'body_rep103') == pytest.approx(
        (0.4, 0.2, -0.1, 0.0, 0.0, 0.3))


def test_feedforward_only_without_gains():
    tracker = VelocityTracker((0.0,) * 4, (0.0,) * 4, 0.3, LIMITS)
    output = tracker.update((0.4, -0.2, 0.1, -0.3), (0, 0, 0, 0), 0.02)
    assert output == pytest.approx([0.4, -0.2, 0.1, -0.3])


def test_proportional_correction_direction():
    tracker = VelocityTracker((1.0, 1.0, 1.0, 1.0), (0.0,) * 4, 0.3, LIMITS)
    # Too slow: the command must grow.
    output = tracker.update((0.5, 0.0, 0.0, 0.0), (0.2, 0.0, 0.0, 0.0), 0.02)
    assert output[0] == pytest.approx(0.8)
    # Too fast: the command must shrink.
    output = tracker.update((0.2, 0.0, 0.0, 0.0), (0.5, 0.0, 0.0, 0.0), 0.02)
    assert output[0] == pytest.approx(-0.1)


def test_output_is_clamped_to_the_saturation_reference():
    tracker = VelocityTracker((5.0, 5.0, 5.0, 5.0), (0.0,) * 4, 0.3, LIMITS)
    output = tracker.update((1.0, 1.0, 1.0, 1.0), (-1.0,) * 4, 0.02)
    assert output == pytest.approx(list(LIMITS))


def test_integral_removes_a_steady_offset():
    # Plant with a command-to-speed gain of 0.2; only the integral can lift
    # the steady command from 0.1 to the 0.5 needed for a 0.1 m/s reference.
    tracker = VelocityTracker((0.0,) * 4, (2.0,) * 4, 0.5, LIMITS)
    desired = (0.1, 0.0, 0.0, 0.0)
    measured = [0.0, 0.0, 0.0, 0.0]
    dt = 0.02
    for _ in range(2000):
        command = tracker.update(desired, measured, dt)
        measured = [0.2 * value for value in command]
    assert measured[0] == pytest.approx(desired[0], abs=1e-3)
    assert command[0] == pytest.approx(0.5, abs=5e-3)


def test_integral_does_not_wind_up_past_the_limit():
    tracker = VelocityTracker((0.0,) * 4, (2.0,) * 4, 0.3, LIMITS)
    # Unreachable reference: the plant only reaches 0.2 m/s per unit command.
    desired = (0.5, 0.0, 0.0, 0.0)
    measured = [0.0, 0.0, 0.0, 0.0]
    for _ in range(2000):
        command = tracker.update(desired, measured, 0.02)
        measured = [0.2 * value for value in command]
    assert command[0] == pytest.approx(0.8)
    assert tracker.integrals[0] == pytest.approx(0.3 / 2.0)


def test_command_filter_disabled_passes_through():
    command_filter = CommandFilter(0.0)
    assert command_filter.update((0.4, -0.2, 0.1, -0.3), 0.02) == (
        pytest.approx([0.4, -0.2, 0.1, -0.3]))


def test_command_filter_first_sample_is_passed_through():
    command_filter = CommandFilter(0.15)
    assert command_filter.update((0.4, 0.0, 0.0, 0.0), 0.02) == (
        pytest.approx([0.4, 0.0, 0.0, 0.0]))


def test_command_filter_first_order_step():
    command_filter = CommandFilter(0.15)
    command_filter.update([0.0] * 4, 0.02)
    out = command_filter.update([1.0] * 4, 0.02)
    alpha = 0.02 / (0.15 + 0.02)
    assert out == pytest.approx([alpha] * 4)


def test_command_filter_reset_renables_the_first_sample():
    command_filter = CommandFilter(0.15)
    command_filter.update([0.0] * 4, 0.02)
    command_filter.update([1.0] * 4, 0.02)
    command_filter.reset()
    assert command_filter.update([0.2] * 4, 0.02) == pytest.approx([0.2] * 4)


def test_reset_clears_the_integrals():
    tracker = VelocityTracker((1.0,) * 4, (2.0,) * 4, 0.3, LIMITS)
    tracker.update((0.3,) * 4, (0.0,) * 4, 0.02)
    assert any(abs(value) > 0.0 for value in tracker.integrals)
    tracker.reset()
    assert tracker.integrals == [0.0] * 4
