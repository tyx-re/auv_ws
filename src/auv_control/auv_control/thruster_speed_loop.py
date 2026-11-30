"""Per-thruster speed loop closed on the Stonefish thruster telemetry.

``thruster_controller`` publishes the normalised setpoints of the four ducts
on an intermediate topic.  This node converts each one into a target rotor
speed and closes a PI loop on the measured ``rpm`` field of
``stonefish_ros2/ThrusterState``.  Its output is the normalised setpoint
actually sent to the simulator and the ESC pulse-width stream for the board,
so the delivered rotor speed no longer depends only on the open-loop rotor
model.

The simulator's rotor model is already a first-order lag (``tau = 0.15 s`` in
``auv_hybrid.scn``), so the visible benefit here is smaller than on the
vehicle, where the ESC has no tachometer loop.  The node uses nothing but the
setpoint and the telemetry, which is exactly the real board interface:
``thruster_states`` gives rpm (and thrust/torque), so the same loop can run
against the real thrusters when the telemetry driver publishes that message.

RPM is used instead of thrust because a tachometer (or an ESC with telemetry)
is a direct measurement, while thrust would need a current/drag model.  The
thrust channel is echoed in the telemetry when a thrust-based loop is wanted.
"""

import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

from stonefish_ros2.msg import ThrusterState

from auv_control.firmware import esc_pulse_us
from auv_control.station_keeping import clamp

AXES = 4


def finite(values, count=AXES):
    """Return ``count`` floats, with a NaN for anything missing or invalid."""
    out = []
    for i in range(count):
        if i < len(values) and math.isfinite(values[i]):
            out.append(float(values[i]))
        else:
            out.append(math.nan)
    return out


class RpmTracker:
    """Feedforward plus PI speed tracking for the four thruster setpoints.

    ``setpoint`` is the normalised command [-1, 1] and ``max_rpm`` the rotor
    speed it asks for at full scale, so the error is normalised by ``max_rpm``
    and the gains are dimensionless.  A channel whose telemetry is missing is
    passed through as feedforward, which is the same command the open-loop
    chain would have sent.
    """

    def __init__(self, kp, ki, integral_limit, max_rpm, count=AXES):
        self.kp = float(kp)
        self.ki = float(ki)
        self.integral_limit = float(integral_limit)
        self.max_rpm = float(max_rpm)
        self.count = count
        self.integrals = [0.0] * count

    def reset(self):
        self.integrals = [0.0] * self.count

    def update(self, setpoints, rpms, dt):
        output = []
        for i in range(self.count):
            setpoint = clamp(setpoints[i], 1.0)
            measured = rpms[i] if i < len(rpms) else math.nan
            if not math.isfinite(measured):
                self.integrals[i] = 0.0
                output.append(setpoint)
                continue

            error = (setpoint * self.max_rpm - measured) / self.max_rpm
            integral = self.integrals[i]
            if self.ki > 0.0 and dt > 0.0:
                limit = self.integral_limit / self.ki
                candidate = clamp(integral + error * dt, limit)
                trial = setpoint + self.kp * error + self.ki * candidate
                # Conditional integration: do not wind up into saturation.
                if abs(trial) <= 1.0 or trial * error < 0.0:
                    integral = candidate
            self.integrals[i] = integral
            output.append(clamp(setpoint + self.kp * error
                                + self.ki * integral, 1.0))
        return output


class ThrusterSpeedLoop(Node):

    def __init__(self):
        super().__init__('thruster_speed_loop')

        self.setpoint_topic = self.declare_parameter(
            'setpoint_topic', 'thruster_setpoints').value
        self.state_topic = self.declare_parameter(
            'thruster_state_topic',
            '/stonefish_ros2/GIRONA500/thruster_states').value
        self.thruster_topic = self.declare_parameter(
            'thruster_topic', '/stonefish_ros2/GIRONA500/thrusters').value
        self.esc_topic = self.declare_parameter(
            'esc_pulse_topic', 'esc_pulse_us').value

        self.enabled = bool(self.declare_parameter('enabled', True).value)
        self.publish_rate = float(
            self.declare_parameter('publish_rate', 100.0).value)
        self.setpoint_timeout = float(
            self.declare_parameter('setpoint_timeout', 0.5).value)
        self.feedback_timeout = float(
            self.declare_parameter('feedback_timeout', 0.5).value)

        # Must match ``max_setpoint`` of the thruster actuators in the
        # scenario (4000 rpm in auv_hybrid.scn).
        self.max_rpm = float(
            self.declare_parameter('max_rpm', 4000.0).value)
        self.kp = float(self.declare_parameter('kp', 1.5).value)
        self.ki = float(self.declare_parameter('ki', 6.0).value)
        self.integral_limit = float(
            self.declare_parameter('integral_limit', 0.3).value)

        self.tracker = RpmTracker(
            self.kp, self.ki, self.integral_limit, self.max_rpm)

        self.setpoints = None
        self.rpms = None
        self.last_setpoint = None
        self.last_state = None
        self.last_tick = None
        self.feedback_warned = False

        self.create_subscription(
            Float64MultiArray, self.setpoint_topic,
            self.setpoint_callback, 10)
        self.create_subscription(
            ThrusterState, self.state_topic, self.state_callback, 10)

        self.thruster_pub = self.create_publisher(
            Float64MultiArray, self.thruster_topic, 10)
        self.esc_pub = self.create_publisher(
            Float64MultiArray, self.esc_topic, 10)

        self.create_timer(
            1.0 / max(self.publish_rate, 1.0), self.update)
        self.get_logger().info(
            f'Thruster speed loop ready: {self.setpoint_topic} + '
            f'{self.state_topic} -> {self.thruster_topic} '
            f'({"closed loop" if self.enabled else "feedforward only"}, '
            f'{self.max_rpm:.0f} rpm full scale), ESC pulses on '
            f'{self.esc_topic}')

    # ------------------------------------------------------------------ input

    def setpoint_callback(self, msg):
        self.setpoints = finite(msg.data)
        self.last_setpoint = self.get_clock().now()

    def state_callback(self, msg):
        self.rpms = finite(msg.rpm)
        self.last_state = self.get_clock().now()

    # --------------------------------------------------------------- control

    def feedback_is_fresh(self, now):
        return (self.last_state is not None
                and (now - self.last_state).nanoseconds * 1e-9
                < self.feedback_timeout)

    def update(self):
        now = self.get_clock().now()
        dt = 0.0
        if self.last_tick is not None:
            # Measure the real period instead of assuming the timer rate.
            dt = (now - self.last_tick).nanoseconds * 1e-9
            dt = max(0.0, min(dt, 0.2))
        self.last_tick = now

        stale = (self.last_setpoint is None
                 or (now - self.last_setpoint).nanoseconds * 1e-9
                 > self.setpoint_timeout)
        if stale:
            self.tracker.reset()
            setpoints = [0.0] * AXES
        elif not self.enabled or not self.feedback_is_fresh(now):
            if not self.feedback_warned and self.enabled:
                self.get_logger().warn(
                    'No fresh thruster telemetry; running feedforward until '
                    'thruster_states arrives or recovers')
                self.feedback_warned = True
            self.tracker.reset()
            setpoints = finite(self.setpoints)
            setpoints = [0.0 if math.isnan(v) else clamp(v, 1.0)
                         for v in setpoints]
        else:
            self.feedback_warned = False
            setpoints = self.tracker.update(self.setpoints, self.rpms, dt)

        self.thruster_pub.publish(Float64MultiArray(data=setpoints))
        self.esc_pub.publish(
            Float64MultiArray(data=[esc_pulse_us(v) for v in setpoints]))


def main(args=None):
    rclpy.init(args=args)
    node = ThrusterSpeedLoop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
