"""Check the rpm loop against the simulator's first-order rotor model.

``auv_hybrid.scn`` gives every thruster ``rotor_dynamics type="first_order"``
with a 0.15 s time constant and a 4000 rpm full-scale setpoint.  The tests
feed ``RpmTracker`` that same plant and check the loop tracks the setpoint,
stays inside the command limits and does not wind up.
"""

import math

import pytest

from auv_control.thruster_speed_loop import RpmTracker, finite

MAX_RPM = 4000.0
TAU = 0.15          # scn: rotor_dynamics first_order time_constant


def first_order_step(tracker, setpoint, omega=0.0, steps=2000, dt=0.01):
    """Run the loop on the simulator's rotor model and return the final rpm."""
    rpm = omega
    for _ in range(steps):
        command = tracker.update([setpoint] * 4, [rpm] * 4, dt)[0]
        target = command * MAX_RPM
        rpm += dt * (target - rpm) / TAU
    return rpm


def test_feedforward_without_telemetry():
    tracker = RpmTracker(1.5, 6.0, 0.3, MAX_RPM)
    output = tracker.update([0.5, -0.25, 0.0, 1.0],
                            [math.nan] * 4, 0.01)
    assert output == pytest.approx([0.5, -0.25, 0.0, 1.0])


def test_error_correction_direction():
    tracker = RpmTracker(1.0, 0.0, 0.3, MAX_RPM)
    # Half-scale setpoint is 2000 rpm; the rotor is too slow, so speed up.
    output = tracker.update([0.5] * 4, [1000.0] * 4, 0.01)
    assert output[0] == pytest.approx(0.5 + 1000.0 / MAX_RPM)
    # Too fast: slow down.
    output = tracker.update([0.5] * 4, [3000.0] * 4, 0.01)
    assert output[0] == pytest.approx(0.5 - 1000.0 / MAX_RPM)


def test_commands_are_clamped():
    tracker = RpmTracker(10.0, 0.0, 0.3, MAX_RPM)
    output = tracker.update([1.0] * 4, [0.0] * 4, 0.01)
    assert output == pytest.approx([1.0] * 4)
    output = tracker.update([-1.0] * 4, [0.0] * 4, 0.01)
    assert output == pytest.approx([-1.0] * 4)


def test_first_order_rotor_is_tracked():
    tracker = RpmTracker(1.5, 6.0, 0.3, MAX_RPM)
    rpm = first_order_step(tracker, 0.5)
    assert rpm == pytest.approx(0.5 * MAX_RPM, rel=0.01)


def test_tracking_is_faster_than_the_open_loop_rotor():
    # After 0.15 s (one open-loop time constant) the open-loop rotor is at
    # 63% of the target; the closed loop should be closer.
    tracker = RpmTracker(1.5, 6.0, 0.3, MAX_RPM)
    rpm = first_order_step(tracker, 0.5, steps=15, dt=0.01)
    assert rpm > 0.70 * 0.5 * MAX_RPM


def test_integral_does_not_wind_up_past_the_limit():
    tracker = RpmTracker(0.0, 6.0, 0.3, MAX_RPM)
    # The setpoint asks for 2000 rpm but the rotor is stuck at 0 rpm; the
    # integral contribution must stop at the configured limit.
    for _ in range(500):
        command = tracker.update([0.5] * 4, [0.0] * 4, 0.01)
    assert command[0] == pytest.approx(0.8)
    assert tracker.integrals[0] == pytest.approx(0.3 / 6.0)


def test_finite_pads_missing_channels_with_nan():
    values = finite([1.0, math.nan, 3.0])
    assert values[0] == pytest.approx(1.0)
    assert math.isnan(values[1])
    assert values[2] == pytest.approx(3.0)
    assert math.isnan(values[3])
