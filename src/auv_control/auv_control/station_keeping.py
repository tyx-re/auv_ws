import math

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node


def yaw_from_quaternion(quaternion):
    """Return the ZYX yaw of a body-in-world quaternion (x, y, z, w)."""
    x, y, z, w = quaternion
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _rotation_matrix(quaternion):
    """Return the body-in-world rotation matrix as a tuple of rows."""
    x, y, z, w = quaternion
    return (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),
         2.0 * (x * z + w * y)),
        (2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z),
         2.0 * (y * z - w * x)),
        (2.0 * (x * z - w * y), 2.0 * (y * z + w * x),
         1.0 - 2.0 * (x * x + y * y)),
    )


def world_to_body(quaternion, vector):
    """Rotate ``vector`` from the odometry world frame into the body frame."""
    r = _rotation_matrix(quaternion)
    x, y, z = vector
    # v_body = R^T v_world
    return (r[0][0] * x + r[1][0] * y + r[2][0] * z,
            r[0][1] * x + r[1][1] * y + r[2][1] * z,
            r[0][2] * x + r[1][2] * y + r[2][2] * z)


def body_to_world(quaternion, vector):
    """Rotate ``vector`` from the body frame into the odometry world frame."""
    r = _rotation_matrix(quaternion)
    x, y, z = vector
    return (r[0][0] * x + r[0][1] * y + r[0][2] * z,
            r[1][0] * x + r[1][1] * y + r[1][2] * z,
            r[2][0] * x + r[2][1] * y + r[2][2] * z)


def body_to_twist(velocity_body, yaw_rate):
    """Convert NED body velocity and yaw rate to a REP-103 Twist.

    ``velocity_body`` is (forward, starboard, down) and ``yaw_rate`` is about
    the world down axis, both as reported for the body frame.  The Twist uses
    the REP-103 body convention (port, up, counter-clockwise).
    """
    msg = Twist()
    msg.linear.x = velocity_body[0]
    msg.linear.y = -velocity_body[1]
    msg.linear.z = -velocity_body[2]
    msg.angular.z = -yaw_rate
    return msg


def wrap_angle(angle):
    """Wrap an angle to [-pi, pi)."""
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, limit):
    return max(-limit, min(limit, value))


def apply_deadband(value, threshold):
    """Treat errors below ``threshold`` as zero to stop command dithering."""
    return 0.0 if abs(value) < threshold else value


def odometry_velocities(linear_velocity, angular_velocity, twist_frame):
    """Convert an odometry twist to the NED body frame used internally.

    ``body_ned`` (the Stonefish convention) is native.  ``body_rep103``
    flips the lateral and vertical axes of both the linear and the angular
    velocity, which is a 180 deg rotation about x; that is the convention
    most DVL drivers publish, so a real sensor can feed this node directly.
    """
    if twist_frame == 'body_rep103':
        return ((linear_velocity[0], -linear_velocity[1],
                 -linear_velocity[2]),
                (angular_velocity[0], -angular_velocity[1],
                 -angular_velocity[2]))
    return linear_velocity, angular_velocity


def valid_odometry(position, orientation, linear_velocity, angular_velocity):
    """Reject the NaN samples Stonefish publishes while loading a scenario.

    Such messages carry NaN positions/velocities and a null quaternion; they
    must not seed the hold point.  A real attitude quaternion has unit norm.
    """
    values = position + orientation + linear_velocity + angular_velocity
    norm = math.sqrt(sum(v * v for v in orientation))
    return all(math.isfinite(v) for v in values) and 0.5 < norm < 1.5


class StationKeeping(Node):

    def __init__(self):
        super().__init__('station_keeping')

        self.odom_topic = self.declare_parameter(
            'odom_topic', '/stonefish_ros2/GIRONA500/odometry').value
        self.odom_twist_frame = str(
            self.declare_parameter('odom_twist_frame', 'body_ned').value)
        self.cmd_vel_in_topic = self.declare_parameter(
            'cmd_vel_in_topic', 'cmd_vel').value
        self.cmd_vel_topic = self.declare_parameter(
            'cmd_vel_topic', 'cmd_vel_hold').value

        self.enabled = bool(
            self.declare_parameter('enabled', True).value)
        self.retarget_on_manual = bool(
            self.declare_parameter('retarget_on_manual', True).value)
        self.manual_timeout = float(
            self.declare_parameter('manual_timeout', 0.5).value)
        self.control_rate = float(
            self.declare_parameter('control_rate', 20.0).value)
        # Stop commanding if the odometry goes silent (simulator paused or
        # crashed); thruster_controller then times out to zero as well.
        self.odom_timeout = float(
            self.declare_parameter('odom_timeout', 0.5).value)

        # NaN means "take the pose the vehicle has when the first odometry
        # message arrives"; a finite value is an explicit hold point.
        self.hold_x = float(self.declare_parameter('hold_x', math.nan).value)
        self.hold_y = float(self.declare_parameter('hold_y', math.nan).value)
        self.hold_z = float(self.declare_parameter('hold_z', math.nan).value)
        self.hold_yaw = float(
            self.declare_parameter('hold_yaw', math.nan).value)

        # Position gains act on the world-frame error and produce a world
        # velocity command [1/s, 1, 1/(s^2)].  kp_pos is deliberately low:
        # the thrusters respond to a normalized command, not to m/s, and the
        # vehicle's drag makes the command-to-speed gain well below one, so
        # these are slow outer-loop gains.  The integral removes the
        # steady-state offset left by the small positive buoyancy.
        self.kp_pos = float(self.declare_parameter('kp_pos', 0.8).value)
        self.kd_pos = float(self.declare_parameter('kd_pos', 0.4).value)
        self.ki_pos = float(self.declare_parameter('ki_pos', 0.15).value)
        self.integral_limit = float(
            self.declare_parameter('integral_limit', 0.25).value)
        self.position_deadband = float(
            self.declare_parameter('position_deadband', 0.03).value)

        # The yaw thrusters are much stronger than the linear ones: a full
        # yaw command turns the vehicle at several rad/s, so the heading loop
        # needs a far smaller gain than the position loop to stay out of a
        # saturation limit cycle.
        self.kp_yaw = float(self.declare_parameter('kp_yaw', 0.2).value)
        self.kd_yaw = float(self.declare_parameter('kd_yaw', 0.3).value)
        self.yaw_deadband = float(
            self.declare_parameter('yaw_deadband', 0.03).value)

        # First-order smoothing of the command (time constant, seconds).  The
        # ducts take about half a second to swing and are much slower than
        # the control loop; smoothing stops tiny corrections from dithering
        # the servos, which otherwise shakes the vehicle.  0 disables it.
        self.command_filter = float(
            self.declare_parameter('command_filter', 0.2).value)

        # Same saturation references as thruster_controller; a command above
        # them is clipped anyway, so clipping here keeps the integral state
        # meaningful.
        self.max_surge = float(
            self.declare_parameter('max_surge', 1.0).value)
        self.max_sway = float(
            self.declare_parameter('max_sway', 0.5).value)
        self.max_heave = float(
            self.declare_parameter('max_heave', 1.0).value)
        self.max_yaw = float(self.declare_parameter('max_yaw', 1.0).value)

        self.position = None
        self.orientation = None
        self.linear_velocity = None
        self.angular_velocity = None
        self.target_position = None
        self.target_yaw = None
        self.integral = [0.0, 0.0, 0.0]
        self.filtered_command = None
        self.manual_msg = None
        self.last_manual = None
        self.last_odom = None
        self.last_tick = None
        self.invalid_odom_warned = False

        self.create_subscription(
            Odometry, self.odom_topic, self.odom_callback, 10)
        self.create_subscription(
            Twist, self.cmd_vel_in_topic, self.cmd_vel_callback, 10)
        self.pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)

        self.create_timer(1.0 / max(self.control_rate, 1.0), self.update)
        self.get_logger().info(
            f'Station keeping ready: {self.odom_topic} feedback, '
            f'{self.cmd_vel_in_topic} -> {self.cmd_vel_topic}; holds '
            f'{"enabled" if self.enabled else "disabled"}')

    # ------------------------------------------------------------------ input

    def odom_callback(self, msg):
        pose = msg.pose.pose
        twist = msg.twist.twist
        position = (pose.position.x, pose.position.y, pose.position.z)
        orientation = (pose.orientation.x, pose.orientation.y,
                       pose.orientation.z, pose.orientation.w)
        linear_velocity = (twist.linear.x, twist.linear.y, twist.linear.z)
        angular_velocity = (twist.angular.x, twist.angular.y, twist.angular.z)

        # While the scenario is loading, Stonefish publishes samples with NaN
        # fields and a null quaternion.  Ignore them: otherwise the first one
        # becomes a NaN hold target that never recovers.
        if not valid_odometry(position, orientation, linear_velocity,
                              angular_velocity):
            if not self.invalid_odom_warned:
                self.get_logger().warn(
                    'Ignoring odometry with non-finite values or an invalid '
                    'orientation; waiting for the simulator to start')
                self.invalid_odom_warned = True
            return

        self.position = position
        self.orientation = orientation
        # The odometry sensor reports both velocities in the body frame;
        # normalise the axis convention to NED body for the rest of the node.
        self.linear_velocity, self.angular_velocity = odometry_velocities(
            linear_velocity, angular_velocity, self.odom_twist_frame)
        self.last_odom = self.get_clock().now()
        if self.target_position is None:
            self.resolve_target()

    def cmd_vel_callback(self, msg):
        self.manual_msg = msg
        self.last_manual = self.get_clock().now()

    # --------------------------------------------------------------- control

    def resolve_target(self):
        """Fill in the hold point, using the configured values where given."""
        x, y, z = self.position
        self.target_position = (
            self.hold_x if math.isfinite(self.hold_x) else x,
            self.hold_y if math.isfinite(self.hold_y) else y,
            self.hold_z if math.isfinite(self.hold_z) else z,
        )
        yaw = yaw_from_quaternion(self.orientation)
        self.target_yaw = (self.hold_yaw if math.isfinite(self.hold_yaw)
                           else yaw)
        self.integral = [0.0, 0.0, 0.0]
        self.get_logger().info(
            'Holding position x=%.3f y=%.3f z=%.3f yaw=%.3f rad'
            % (*self.target_position, self.target_yaw))

    def retarget(self):
        """Make the current pose the hold point (used while teleoperating)."""
        self.target_position = self.position
        self.target_yaw = yaw_from_quaternion(self.orientation)
        self.integral = [0.0, 0.0, 0.0]

    def odom_is_fresh(self, now):
        return (self.last_odom is not None
                and (now - self.last_odom).nanoseconds * 1e-9
                < self.odom_timeout)

    def update(self):
        now = self.get_clock().now()
        dt = 0.0
        if self.last_tick is not None:
            dt = (now - self.last_tick).nanoseconds * 1e-9
            dt = max(0.0, min(dt, 0.2))
        self.last_tick = now

        manual = (self.last_manual is not None
                  and self.manual_msg is not None
                  and (now - self.last_manual).nanoseconds * 1e-9
                  < self.manual_timeout)
        if manual:
            # Forward human/navigator commands even if the odometry is stale;
            # without fresh feedback there is nothing to retarget to.
            if self.retarget_on_manual and self.odom_is_fresh(now):
                self.retarget()
            self.filtered_command = None
            self.pub.publish(self.manual_msg)
            return

        if not self.enabled or not self.odom_is_fresh(now):
            return
        if self.target_position is None:
            return

        self.publish_hold(dt)

    def publish_hold(self, dt):
        error = [
            apply_deadband(self.target_position[i] - self.position[i],
                           self.position_deadband)
            for i in range(3)
        ]

        if self.ki_pos > 0.0:
            # Anti-windup: cap the integral contribution at integral_limit.
            limit = self.integral_limit / self.ki_pos
            self.integral = [clamp(self.integral[i] + error[i] * dt, limit)
                             for i in range(3)]

        velocity_world = body_to_world(self.orientation,
                                       self.linear_velocity)
        desired_world = [
            self.kp_pos * error[i]
            - self.kd_pos * velocity_world[i]
            + self.ki_pos * self.integral[i]
            for i in range(3)
        ]
        desired_body = world_to_body(self.orientation, desired_world)
        surge = clamp(desired_body[0], self.max_surge)
        sway = clamp(desired_body[1], self.max_sway)
        heave = clamp(desired_body[2], self.max_heave)

        yaw = yaw_from_quaternion(self.orientation)
        yaw_error = apply_deadband(wrap_angle(self.target_yaw - yaw),
                                   self.yaw_deadband)
        yaw_rate = clamp(self.kp_yaw * yaw_error
                         - self.kd_yaw * self.angular_velocity[2],
                         self.max_yaw)

        command = [surge, sway, heave, yaw_rate]
        if self.command_filter > 0.0 and dt > 0.0:
            alpha = dt / (self.command_filter + dt)
            if self.filtered_command is None:
                self.filtered_command = list(command)
            else:
                self.filtered_command = [
                    previous + alpha * (new - previous)
                    for previous, new in zip(self.filtered_command, command)]
            command = self.filtered_command

        self.pub.publish(body_to_twist(tuple(command[:3]), command[3]))


def main(args=None):
    rclpy.init(args=args)
    node = StationKeeping()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
