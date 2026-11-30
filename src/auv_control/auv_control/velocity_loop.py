"""Inner body-velocity loop for the hybrid AUV.

``station_keeping`` (or the navigator, or the keyboard) publishes a desired
REP-103 body velocity.  This node closes a PI loop on the body velocity
measured by the odometry and forwards the corrected command to
``thruster_controller``, which normalises and allocates it to the four ducts.

Without this loop the velocity command is only a thrust reference: the
achieved speed depends on drag, buoyancy, current and attitude, so the outer
pose loop has to fight an unknown command-to-speed gain.  The loop makes the
velocity command mean what it says, which is what lets the pose loop be tuned
independently of the thrust curve.

Feedback is a ``nav_msgs/Odometry`` message.  In the simulator that is the
Stonefish odometry; on the vehicle point ``odom_topic`` at the DVL/INS or
dead-reckoned odometry instead and set ``twist_frame`` to the convention that
driver publishes.
"""

import math

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node

from auv_control.station_keeping import body_to_twist, clamp, valid_odometry

AXES = 6


def measured_twist(linear_velocity, angular_velocity, twist_frame):
    """Return the REP-103 body twist from an odometry twist.

    The result is (surge, sway, heave, roll_rate, pitch_rate, yaw_rate).
    Stonefish reports the body velocities in NED body axes (x forward,
    y starboard, z down).  REP-103 uses x forward, y port, z up, which is the
    same frame rotated 180 deg about x, so the linear and angular y and z
    components change sign while the roll rate about x does not.
    ``body_rep103`` accepts a driver that already publishes the REP-103 body
    convention (common for DVL drivers).
    """
    if twist_frame == 'body_rep103':
        return (float(linear_velocity[0]), float(linear_velocity[1]),
                float(linear_velocity[2]), float(angular_velocity[0]),
                float(angular_velocity[1]), float(angular_velocity[2]))
    twist = body_to_twist(linear_velocity, angular_velocity[2])
    return (twist.linear.x, twist.linear.y, twist.linear.z,
            float(angular_velocity[0]), -float(angular_velocity[1]),
            twist.angular.z)


def clamp_axes(values, limits):
    return [clamp(value, limit) for value, limit in zip(values, limits)]


class CommandFilter:
    """First-order smoothing of the published velocity command.

    The loop can react to an attitude-induced velocity change within one
    control period, but the duct servos need about half a second to swing.
    Stepping the allocation every period excites the vehicle's lightly damped
    roll mode, so the command is smoothed before it reaches the allocation.
    The first sample after a reset is passed through unchanged, which keeps a
    0.15 s time constant from delaying the very first command.
    """

    def __init__(self, time_constant):
        self.time_constant = float(time_constant)
        self.filtered = None

    def reset(self):
        self.filtered = None

    def update(self, target, dt):
        target = [float(value) for value in target]
        if self.time_constant <= 0.0 or dt <= 0.0:
            self.filtered = list(target)
            return list(target)
        if self.filtered is None:
            self.filtered = list(target)
        else:
            alpha = dt / (self.time_constant + dt)
            self.filtered = [previous + alpha * (new - previous)
                             for previous, new in zip(self.filtered, target)]
        return list(self.filtered)


class VelocityTracker:
    """Feedforward plus PI tracking of the four body-velocity channels.

    The reference is passed through as the feedforward term, so with the loop
    disabled, or before the first odometry arrives, the vehicle receives the
    same command it received without this node.  The PI term only adds the
    correction that pulls the measured velocity onto the reference.

    The integral uses conditional integration: it is frozen when the axis is
    saturated and the error would push the output further into the limit,
    which keeps the integrator from winding up while the thrusters are maxed.
    """

    def __init__(self, kp, ki, integral_limit, limits):
        self.kp = [float(value) for value in kp]
        self.ki = [float(value) for value in ki]
        self.integral_limit = float(integral_limit)
        self.limits = [float(value) for value in limits]
        self.integrals = [0.0] * len(self.kp)

    def reset(self):
        self.integrals = [0.0] * len(self.kp)

    def update(self, desired, measured, dt):
        output = []
        for i, (reference, actual) in enumerate(zip(desired, measured)):
            error = reference - actual
            integral = self.integrals[i]
            if self.ki[i] > 0.0 and dt > 0.0:
                limit = self.integral_limit / self.ki[i]
                candidate = clamp(integral + error * dt, limit)
                trial = (reference + self.kp[i] * error
                         + self.ki[i] * candidate)
                if abs(trial) <= self.limits[i] or trial * error < 0.0:
                    integral = candidate
            self.integrals[i] = integral
            output.append(clamp(reference + self.kp[i] * error
                                + self.ki[i] * integral, self.limits[i]))
        return output


class VelocityLoop(Node):

    def __init__(self):
        super().__init__('velocity_loop')

        self.cmd_vel_in_topic = self.declare_parameter(
            'cmd_vel_in_topic', 'cmd_vel_hold').value
        self.cmd_vel_out_topic = self.declare_parameter(
            'cmd_vel_out_topic', 'cmd_vel_tracked').value
        self.odom_topic = self.declare_parameter(
            'odom_topic', '/stonefish_ros2/GIRONA500/odometry').value

        self.enabled = bool(self.declare_parameter('enabled', True).value)
        self.twist_frame = str(
            self.declare_parameter('odom_twist_frame', 'body_ned').value)
        self.control_rate = float(
            self.declare_parameter('control_rate', 50.0).value)
        self.cmd_timeout = float(
            self.declare_parameter('cmd_timeout', 0.5).value)
        self.odom_timeout = float(
            self.declare_parameter('odom_timeout', 0.5).value)

        # Same saturation references as thruster_controller: the command sent
        # onwards is a body velocity in m/s (rad/s for yaw) that the thruster
        # controller normalises.  Keeping them identical means saturation is
        # handled once, here, and the integral sees the real limit.
        self.max_surge = float(self.declare_parameter('max_surge', 1.0).value)
        self.max_sway = float(self.declare_parameter('max_sway', 0.5).value)
        self.max_heave = float(self.declare_parameter('max_heave', 1.0).value)
        self.max_yaw = float(self.declare_parameter('max_yaw', 1.0).value)
        self.max_roll = float(self.declare_parameter('max_roll', 2.0).value)
        self.max_pitch = float(
            self.declare_parameter('max_pitch', 2.0).value)
        self.limits = (self.max_surge, self.max_sway, self.max_heave,
                       self.max_roll, self.max_pitch, self.max_yaw)

        self.kp_linear = float(
            self.declare_parameter('kp_linear', 1.0).value)
        self.ki_linear = float(
            self.declare_parameter('ki_linear', 2.0).value)
        # Roll and pitch references are normally zero: these loops are rate
        # dampers for the lightly damped body modes, so their integral is
        # off by default (integrating a rate is an angle demand, which is
        # not what an attitude-free damper wants).
        # 1.0 was the best point in the simulator sweep (0, 0.5, 1.0, 1.5);
        # 1.5 oscillates badly under the 1 m/s current.
        self.kp_roll = float(self.declare_parameter('kp_roll', 1.0).value)
        self.ki_roll = float(self.declare_parameter('ki_roll', 0.0).value)
        self.kp_pitch = float(self.declare_parameter('kp_pitch', 1.0).value)
        self.ki_pitch = float(self.declare_parameter('ki_pitch', 0.0).value)
        self.kp_angular = float(
            self.declare_parameter('kp_angular', 1.0).value)
        self.ki_angular = float(
            self.declare_parameter('ki_angular', 2.0).value)
        self.integral_limit = float(
            self.declare_parameter('integral_limit', 0.3).value)
        # Optional smoothing of the published command.  It was added to keep
        # the duct servos from stepping the allocation, but the simulation
        # showed that a 0.15 s low pass barely attenuates the ~0.8 Hz roll
        # mode while adding phase lag, so it is disabled by default.
        self.command_filter = float(
            self.declare_parameter('command_filter', 0.0).value)
        self.filter = CommandFilter(self.command_filter)

        self.tracker = VelocityTracker(
            (self.kp_linear, self.kp_linear, self.kp_linear,
             self.kp_roll, self.kp_pitch, self.kp_angular),
            (self.ki_linear, self.ki_linear, self.ki_linear,
             self.ki_roll, self.ki_pitch, self.ki_angular),
            self.integral_limit, self.limits)

        self.desired = [0.0] * AXES
        self.measured = None
        self.last_cmd = None
        self.last_odom = None
        self.last_tick = None
        self.invalid_odom_warned = False

        self.create_subscription(
            Twist, self.cmd_vel_in_topic, self.cmd_vel_callback, 10)
        self.create_subscription(
            Odometry, self.odom_topic, self.odom_callback, 10)
        self.pub = self.create_publisher(
            Twist, self.cmd_vel_out_topic, 10)

        self.create_timer(
            1.0 / max(self.control_rate, 1.0), self.update)
        self.get_logger().info(
            f'Velocity loop ready: {self.cmd_vel_in_topic} + '
            f'{self.odom_topic} -> {self.cmd_vel_out_topic}; '
            f'{"closed loop" if self.enabled else "feedforward only"}')

    # ------------------------------------------------------------------ input

    def cmd_vel_callback(self, msg):
        desired = [float(msg.linear.x), float(msg.linear.y),
                   float(msg.linear.z), float(msg.angular.x),
                   float(msg.angular.y), float(msg.angular.z)]
        if not all(math.isfinite(value) for value in desired):
            self.get_logger().warn(
                'Ignoring cmd_vel with non-finite values',
                throttle_duration_sec=2.0)
            return
        self.desired = desired
        self.last_cmd = self.get_clock().now()

    def odom_callback(self, msg):
        pose = msg.pose.pose
        twist = msg.twist.twist
        position = (pose.position.x, pose.position.y, pose.position.z)
        orientation = (pose.orientation.x, pose.orientation.y,
                       pose.orientation.z, pose.orientation.w)
        linear = (twist.linear.x, twist.linear.y, twist.linear.z)
        angular = (twist.angular.x, twist.angular.y, twist.angular.z)

        if not valid_odometry(position, orientation, linear, angular):
            if not self.invalid_odom_warned:
                self.get_logger().warn(
                    'Ignoring odometry with non-finite values or an invalid '
                    'orientation; running feedforward only until it recovers')
                self.invalid_odom_warned = True
            return

        self.measured = measured_twist(linear, angular, self.twist_frame)
        self.last_odom = self.get_clock().now()

    # --------------------------------------------------------------- control

    def odom_is_fresh(self, now):
        return (self.last_odom is not None
                and (now - self.last_odom).nanoseconds * 1e-9
                < self.odom_timeout)

    def cmd_is_fresh(self, now):
        return (self.last_cmd is not None
                and (now - self.last_cmd).nanoseconds * 1e-9
                < self.cmd_timeout)

    def update(self):
        now = self.get_clock().now()
        dt = 0.0
        if self.last_tick is not None:
            dt = (now - self.last_tick).nanoseconds * 1e-9
            dt = max(0.0, min(dt, 0.2))
        self.last_tick = now

        # No command upstream: stop the thrusters, exactly as the open-loop
        # chain did when cmd_vel timed out in thruster_controller.  This is
        # the one path that bypasses the filter, so a dead controller really
        # does remove thrust immediately.
        if not self.cmd_is_fresh(now):
            self.tracker.reset()
            self.filter.reset()
            self.publish([0.0] * AXES)
            return

        # Without fresh feedback this is the same feedforward command the
        # vehicle had before the loop existed; better than stopping, because
        # the outer pose loop may still be relying on it.
        if not self.enabled or not self.odom_is_fresh(now):
            self.tracker.reset()
            target = clamp_axes(self.desired, self.limits)
        else:
            target = self.tracker.update(self.desired, self.measured, dt)

        self.publish(self.filter.update(target, dt))

    def publish(self, axes):
        msg = Twist()
        msg.linear.x = axes[0]
        msg.linear.y = axes[1]
        msg.linear.z = axes[2]
        msg.angular.x = axes[3]
        msg.angular.y = axes[4]
        msg.angular.z = axes[5]
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = VelocityLoop()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
