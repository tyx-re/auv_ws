"""Check the ported AUV-v5 board mapping against its calibration values."""

import math

import pytest

from auv_control import firmware as fw


def test_pwm_timing():
    # 1 MHz tick, PWM_NUM = 20000 -> 20 ms frame at 50 Hz.
    assert fw.PWM_PERIOD_US == pytest.approx(20000.0)
    assert fw.duty_to_us(0.075) == pytest.approx(1500.0)


@pytest.mark.parametrize('command, pulse', [
    (-1.0, 1700.0),     # PROPELLER_MIN, max reverse
    (-0.5, 1600.0),     # half of the reverse range
    (0.0, 1500.0),      # neutral
    (0.5, 1400.0),      # half of the forward range
    (1.0, 1300.0),      # PROPELLER_MAX, max forward
])
def test_esc_pulse(command, pulse):
    assert fw.esc_pulse_us(command) == pytest.approx(pulse, abs=1e-6)


def test_esc_saturates_outside_normalized_range():
    assert fw.esc_pulse_us(5.0) == pytest.approx(1300.0)
    assert fw.esc_pulse_us(-5.0) == pytest.approx(1700.0)


def test_speed_calc_range_is_asymmetric():
    assert fw.speed_calc_from_normalized(1.0) == pytest.approx(fw.PROPELLER_MAX)
    assert fw.speed_calc_from_normalized(-1.0) == pytest.approx(fw.PROPELLER_MIN)
    assert fw.speed_calc_from_normalized(0.0) == pytest.approx(0.0)


def test_propeller_duty_limits():
    assert fw.propeller_duty(0.0) == pytest.approx(fw.PROPELLER_MIDDLE_PWM)
    assert fw.propeller_duty(fw.PROPELLER_MAX) == pytest.approx(
        fw.PROPELLER_PWM_ERR - fw.PROPELLER_MAX_PWM)
    assert fw.propeller_duty(fw.PROPELLER_MIN) == pytest.approx(
        fw.PROPELLER_PWM_ERR - fw.PROPELLER_MIN_PWM)


@pytest.mark.parametrize('angle, pulse', [
    (0.0, 900.0),
    (math.pi / 2, 1500.0),
    (math.pi, 2100.0),
])
def test_servo_pulse(angle, pulse):
    assert fw.duty_to_us(fw.servo_duty(angle)) == pytest.approx(pulse, abs=1e-6)


def test_servo_deadband_is_neutral():
    assert fw.servo_duty(math.pi / 2 + 0.01) == pytest.approx(
        fw.SERVO_MIDDLE_PWM)
    assert fw.servo_duty(math.pi / 2 + 0.02) != pytest.approx(
        fw.SERVO_MIDDLE_PWM)
