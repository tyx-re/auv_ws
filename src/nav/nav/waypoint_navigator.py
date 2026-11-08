import math
from collections import deque

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node


def wrap_angle(angle):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def quaternion_to_yaw(q):
    """Yaw angle of a quaternion about the NED z (down) axis."""
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                      1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class WaypointNavigator(Node):

    def __init__(self):
        super().__init__('waypoint_navigator')

        # Topics
        self.odom_topic = self.declare_parameter(
            'odom_topic', '/stonefish_ros2/GIRONA500/odometry').value
        self.cmd_vel_topic = self.declare_parameter(
            'cmd_vel_topic', 'cmd_vel').value
        self.goal_topic = self.declare_parameter(
            'goal_topic', '/stonefish_ros2/GIRONA500/goal_pose').value
        self.path_topic = self.declare_parameter(
            'path_topic', '/stonefish_ros2/GIRONA500/goal_path').value

        self.declare_parameter('waypoints', [],
                               ParameterDescriptor(dynamic_typing=True))

        # Controller
        self.control_rate = float(self.declare_parameter('control_rate', 20.0).value)
        self.max_surge = float(self.declare_parameter('max_surge', 0.7).value)
        self.max_yaw = float(self.declare_parameter('max_yaw', 0.8).value)
        self.max_heave = float(self.declare_parameter('max_heave', 1.0).value)
        self.kp_dist = float(self.declare_parameter('kp_dist', 0.5).value)
        # The four tilted ducts give a large yaw moment for a small command
        # (about 3 rad/s of yaw rate per unit of normalized command), while the
        # duct servos take ~0.4 s to swing: a crisp heading loop rings.  Slow
        # gains and a strong rate term keep the heading settled.
        self.kp_yaw = float(self.declare_parameter('kp_yaw', 0.3).value)
        self.kd_yaw = float(self.declare_parameter('kd_yaw', 0.5).value)
        self.kd_speed = float(self.declare_parameter('kd_speed', 1.0).value)
        self.kp_hold = float(self.declare_parameter('kp_hold', 0.6).value)
        self.kd_hold = float(self.declare_parameter('kd_hold', 1.0).value)
        self.max_hold_speed = float(
            self.declare_parameter('max_hold_speed', 0.3).value)
        self.kp_depth = float(self.declare_parameter('kp_depth', 1.0).value)
        self.ki_depth = float(self.declare_parameter('ki_depth', 0.15).value)
        self.kd_depth = float(self.declare_parameter('kd_depth', 2.0).value)
        # Feedforward heave command that cancels the positive buoyancy of the
        # model.  Thrust is quadratic in the thruster command, so the ~0.35 N
        # of excess buoyancy takes about 14 % of the vertical authority.
        self.heave_bias = float(
            self.declare_parameter('heave_bias', -0.14).value)
        self.max_depth_integral = float(
            self.declare_parameter('max_depth_integral', 2.0).value)
        self.tol_xy = float(self.declare_parameter('goal_tolerance_xy', 0.5).value)
        self.tol_z = float(self.declare_parameter('goal_tolerance_z', 0.3).value)

        # Safety limits
        self.min_depth = float(self.declare_parameter('min_depth', 0.5).value)
        self.max_depth = float(self.declare_parameter('max_depth', 8.0).value)
        self.odom_timeout = float(self.declare_parameter('odom_timeout', 1.0).value)

        self.odom = None          # (x, y, z, yaw, vz_down, wz)
        self.odom_stamp = None
        self.goals = deque()
        self.hold_goal = None     # last waypoint, kept for station keeping
        self.depth_integral = 0.0

        self.create_subscription(Odometry, self.odom_topic,
                                 self.odom_callback, 10)
        self.create_subscription(PoseStamped, self.goal_topic,
                                 self.goal_callback, 10)
        self.create_subscription(Path, self.path_topic,
                                 self.path_callback, 10)
        self.cmd_vel_pub = self.create_publisher(
            Twist, self.cmd_vel_topic, 10)

        self.load_waypoint_parameter()

        period = 1.0 / max(self.control_rate, 1.0)
        self.create_timer(period, self.control_loop)
        self.get_logger().info(
            f'Waypoint navigator ready: odom={self.odom_topic}, '
            f'cmd_vel={self.cmd_vel_topic}, goals={self.goal_topic}, '
            f'path={self.path_topic}')

    # ------------------------------------------------------------------ input

    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        twist = msg.twist.twist
        # Odometry twist is expressed in the body frame (NED: z down).
        self.odom = (p.x, p.y, p.z, quaternion_to_yaw(q),
                     twist.linear.x, twist.linear.y,
                     twist.linear.z, twist.angular.z)
        self.odom_stamp = self.get_clock().now()

    def goal_callback(self, msg):
        p = msg.pose.position
        self.add_goal(p.x, p.y, p.z, 'goal_pose')

    def path_callback(self, msg):
        self.goals.clear()
        self.hold_goal = None
        for pose_stamped in msg.poses:
            p = pose_stamped.pose.position
            self.goals.append(self.clamp_depth((p.x, p.y, p.z)))
        if self.goals:
            self.get_logger().info(
                f'New mission with {len(self.goals)} waypoint(s).')
        else:
            self.get_logger().info('Empty path received; mission cleared.')

    def add_goal(self, x, y, z, source):
        goal = self.clamp_depth((x, y, z))
        if abs(goal[2] - z) > 1e-6:
            self.get_logger().warning(
                f'Requested depth {z:.2f} m clamped to {goal[2]:.2f} m '
                f'(limits {self.min_depth:.2f}-{self.max_depth:.2f} m).')
        self.hold_goal = None
        self.goals.append(goal)
        self.get_logger().info(
            f'{source}: waypoint ({goal[0]:.2f}, {goal[1]:.2f}, '
            f'depth {goal[2]:.2f}); {len(self.goals)} in queue.')

    def clamp_depth(self, goal):
        return (goal[0], goal[1], min(max(goal[2], self.min_depth), self.max_depth))

    def load_waypoint_parameter(self):
        value = self.get_parameter('waypoints').value
        if value is None or value == []:
            return
        if not isinstance(value, (list, tuple)):
            self.get_logger().error(
                'Parameter "waypoints" must be a flat [x, y, depth, ...] '
                f'array, got {type(value).__name__}; ignoring it.')
            return
        if len(value) % 3 != 0:
            self.get_logger().error(
                'Parameter "waypoints" length must be a multiple of 3; '
                f'got {len(value)} values, ignoring it.')
            return
        for i in range(0, len(value), 3):
            self.goals.append(self.clamp_depth(
                (float(value[i]), float(value[i + 1]), float(value[i + 2]))))
        self.get_logger().info(
            f'Loaded {len(self.goals)} waypoint(s) from parameter.')

    # --------------------------------------------------------------- control

    def control_loop(self):
        now = self.get_clock().now()
        if (self.odom is None or self.odom_stamp is None
                or (now - self.odom_stamp).nanoseconds * 1e-9 > self.odom_timeout):
            self.publish_command(0.0, 0.0, 0.0)
            return

        holding = False
        if self.goals:
            goal = self.goals[0]
        elif self.hold_goal is not None:
            goal = self.hold_goal
            holding = True
        else:
            self.depth_integral = 0.0
            self.publish_command(0.0, 0.0, 0.0)
            return

        x, y, z, yaw, vx, vy, vz_down, wz = self.odom
        gx, gy, gz = goal

        dx = gx - x
        dy = gy - y
        dist = math.hypot(dx, dy)
        depth_err = gz - z           # positive: need to go deeper

        if not holding and dist < self.tol_xy and abs(depth_err) < self.tol_z:
            reached = self.goals.popleft()
            if self.goals:
                self.get_logger().info(
                    f'Waypoint reached: ({reached[0]:.2f}, {reached[1]:.2f}, '
                    f'depth {reached[2]:.2f}); {len(self.goals)} remaining.')
            else:
                self.hold_goal = reached
                self.get_logger().info(
                    f'Waypoint reached: ({reached[0]:.2f}, {reached[1]:.2f}, '
                    f'depth {reached[2]:.2f}); mission complete, holding position.')
            self.depth_integral = 0.0
            self.publish_command(0.0, 0.0, 0.0)
            return

        # Heading control: yaw > 0 turns starboard in NED.  Within the arrival
        # radius (and when holding) keep the current heading so the depth loop
        # can settle without chasing a noisy bearing.
        desired_yaw = (math.atan2(dy, dx)
                       if not holding and dist > self.tol_xy else yaw)
        yaw_err = wrap_angle(desired_yaw - yaw)
        yaw_cmd = self.saturate(
            self.kp_yaw * yaw_err - self.kd_yaw * wz, self.max_yaw)

        # Horizontal control.  On approach: speed proportional to distance,
        # reduced while misaligned, with velocity feedback so the vehicle
        # brakes instead of coasting past the waypoint (thrust takes ~0.4 s to
        # change the speed, and the ducts are also busy with depth).  Inside
        # the arrival radius -- and while holding -- the same law runs on the
        # body-frame offset so the vehicle stays over the waypoint instead of
        # drifting with whatever residual thrust the tilted ducts leave.
        sway = 0.0
        if holding or dist < self.tol_xy:
            # NED body frame: x forward, y starboard.
            ex = math.cos(yaw) * dx + math.sin(yaw) * dy
            ey = -math.sin(yaw) * dx + math.cos(yaw) * dy
            speed = self.saturate(self.kp_hold * ex - self.kd_hold * vx,
                                  self.max_hold_speed)
            sway = self.saturate(self.kp_hold * ey - self.kd_hold * vy,
                                 self.max_hold_speed)
        else:
            speed = min(self.max_surge, self.kp_dist * dist)
            speed *= max(0.0, math.cos(yaw_err))
            speed -= self.kd_speed * vx
            speed = self.saturate(speed, self.max_surge)

        # Depth control: a positive heave command pushes up, hence the sign.
        # heave_bias compensates the fixed positive buoyancy of the model.
        # depth_err = gz - z, so its time derivative is -vz_down; the damping
        # term in the up command is therefore +kd_depth * vz_down.
        up_unsat = (self.heave_bias
                    - self.kp_depth * depth_err
                    - self.ki_depth * self.depth_integral
                    + self.kd_depth * vz_down)
        # Conditional integration avoids wind-up while the heave command is
        # saturated (for example during the initial dive).
        if abs(up_unsat) < self.max_heave:
            self.depth_integral = max(
                -self.max_depth_integral,
                min(self.max_depth_integral,
                    self.depth_integral + depth_err / max(self.control_rate, 1.0)))
            up_unsat = (self.heave_bias
                        - self.kp_depth * depth_err
                        - self.ki_depth * self.depth_integral
                        + self.kd_depth * vz_down)
        up_cmd = self.saturate(up_unsat, self.max_heave)

        self.publish_command(speed, yaw_cmd, up_cmd, sway)

    def publish_command(self, forward, yaw, up, sway=0.0):
        """Publish a body velocity command for the thruster controller.

        ``forward`` and ``up`` are in m/s, ``yaw`` in rad/s and ``sway`` in
        m/s, all in the NED body convention used above (yaw positive to
        starboard, sway positive to starboard, up positive).  The REP-103
        twist published here uses y left and yaw counter-clockwise, hence the
        sign changes.  Thrust allocation and the mapping to the board's
        ESC/servo commands are done by the auv_control package.
        """
        msg = Twist()
        msg.linear.x = float(forward)
        msg.linear.y = -float(sway)
        msg.linear.z = float(up)
        msg.angular.z = -float(yaw)
        self.cmd_vel_pub.publish(msg)

    @staticmethod
    def saturate(value, limit):
        return max(-limit, min(limit, value))


def main(args=None):
    rclpy.init(args=args)
    node = WaypointNavigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Leave the thrusters idle when the node stops.
        if rclpy.ok():
            node.publish_command(0.0, 0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
