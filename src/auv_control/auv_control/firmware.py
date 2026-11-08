import math

# --- PWM timing (main.h, tim.c) ------------------------------------------
PWM_PERIOD_TICKS = 20000        # PWM_NUM
PWM_TICK_US = 1.0               # 240 MHz / (239 + 1)
PWM_PERIOD_US = PWM_PERIOD_TICKS * PWM_TICK_US

# --- propeller calibration (motor_dev.h) ---------------------------------
PROPELLER_MIN = -1.74
PROPELLER_MIDDLE = 0.0
PROPELLER_MAX = 3.48
PROPELLER_MIN_PWM = 0.065
PROPELLER_MIDDLE_PWM = 0.075
PROPELLER_MAX_PWM = 0.085
PROPELLER_PWM_ERR = 0.15        # inverted ESC channel correction

# --- servo calibration (motor_dev.h, control.h) --------------------------
SERVO_MIN = 0.0
SERVO_MIDDLE = 0.5 * math.pi
SERVO_MAX = math.pi
SERVO_MIN_PWM = 0.045
SERVO_MIDDLE_PWM = 0.075
SERVO_MAX_PWM = 0.105
SERVO_DEADBAND = 0.017          # rad, |angle - SERVO_MIDDLE| below this = neutral


def data_calc(data, max_data, min_data, max_pwm, min_pwm):
    """Linear map with saturation -- ``mathtool_lib.c:data_calc``."""
    if data > max_data:
        return max_pwm
    if data < min_data:
        return min_pwm
    return ((data - min_data) / (max_data - min_data)) * (max_pwm - min_pwm) + min_pwm


def propeller_duty(speed_calc):
    """``speed_calc`` -> ESC duty written to the timer.

    Port of ``propeller_calcspeed()`` including the ``PROPELLER_PWM_ERR``
    channel inversion.  Duty is in [0.065, 0.085]; 0.075 is neutral.
    """
    if speed_calc >= 0.0:
        pwm = data_calc(speed_calc, PROPELLER_MAX, PROPELLER_MIDDLE,
                        PROPELLER_MAX_PWM, PROPELLER_MIDDLE_PWM)
    else:
        pwm = data_calc(speed_calc, PROPELLER_MIDDLE, PROPELLER_MIN,
                        PROPELLER_MIDDLE_PWM, PROPELLER_MIN_PWM)
    return PROPELLER_PWM_ERR - pwm


def servo_duty(angle):
    """Servo angle [rad] -> duty written to the timer.

    Port of ``servo_calcangle()``: 900 us at 0 rad, 1500 us at pi/2 (also
    inside the +-0.017 rad deadband) and 2100 us at pi.
    """
    if abs(angle - SERVO_MIDDLE) >= SERVO_DEADBAND:
        return data_calc(angle, SERVO_MAX, SERVO_MIN,
                         SERVO_MAX_PWM, SERVO_MIN_PWM)
    return SERVO_MIDDLE_PWM


def duty_to_us(duty):
    """Timer duty cycle -> pulse width on the signal wire, microseconds."""
    return duty * PWM_PERIOD_US


def speed_calc_from_normalized(command):
    """Normalized body command [-1, 1] -> firmware ``speed_calc`` units.

    The full forward range is 3.48 units, the full reverse range 1.74, so a
    normalized command uses whatever part of the range it needs on its side.
    """
    command = max(-1.0, min(1.0, command))
    return command * (PROPELLER_MAX if command >= 0.0 else -PROPELLER_MIN)


def esc_pulse_us(command):
    """Normalized command [-1, 1] -> ESC pulse width in microseconds."""
    return duty_to_us(propeller_duty(speed_calc_from_normalized(command)))
