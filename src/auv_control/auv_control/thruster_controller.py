import math

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from auv_control.allocation import JOINT_NAMES, allocate, make_continuous
from auv_control.firmware import SERVO_MIDDLE, esc_pulse_us, servo_duty, duty_to_us


class ThrusterController(Node):

    def __init__(self):
        super().__init__('thruster_controller')

        self.cmd_vel_topic = self.declare_parameter(
            'cmd_vel_topic', 'cmd_vel').value
        self.thruster_topic = self.declare_parameter(
            'thruster_topic', '/stonefish_ros2/GIRONA500/thrusters').value
        self.servo_topic = self.declare_parameter(
            'servo_topic', '/stonefish_ros2/GIRONA500/servos').value
        self.esc_topic = self.declare_parameter(
            'esc_pulse_topic', 'esc_pulse_us').value
        self.servo_pulse_topic = self.declare_parameter(
            'servo_pulse_topic', 'servo_pulse_us').value
        # With thruster_speed_loop in the chain the ESC pulses must be derived
        # from the loop output, not from this node's feedforward setpoints.
        self.publish_esc = bool(
            self.declare_parameter('publish_esc', True).value)

        # Joint names in the simulator carry the robot name, because the
        # scenario parser stores them as <robot>/<joint>.
        self.joint_prefix = self.declare_parameter(
            'joint_prefix', 'GIRONA500').value
        self.joint_names = [f'{self.joint_prefix}/{n}' for n in JOINT_NAMES]

        # Body speeds at which the thrusters reach full command.  These are
        # command-saturation references, not measured top speeds.
        self.max_surge = float(self.declare_parameter('max_surge', 1.0).value)
        self.max_sway = float(self.declare_parameter('max_sway', 0.5).value)
        self.max_heave = float(self.declare_parameter('max_heave', 1.0).value)
        self.max_yaw = float(self.declare_parameter('max_yaw', 1.0).value)
        # Roll/pitch rate references and the differential-vertical authority
        # that turns a rate demand into a duct differential.
        self.max_roll = float(self.declare_parameter('max_roll', 2.0).value)
        self.max_pitch = float(self.declare_parameter('max_pitch', 2.0).value)
        self.roll_pitch_gain = float(
            self.declare_parameter('roll_pitch_gain', 0.5).value)

        self.publish_rate = float(
            self.declare_parameter('publish_rate', 50.0).value)
        self.cmd_vel_timeout = float(
            self.declare_parameter('cmd_vel_timeout', 0.5).value)

        # surge, sway, heave, yaw, roll, pitch
        self.command = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.last_cmd = None
        # Previous duct angles: the allocator has two equivalent solutions per
        # duct, and the controller keeps the one nearest to the current pose
        # instead of swinging the duct half a turn on every sign change.
        self.last_angles = [0.0] * len(JOINT_NAMES)

        self.create_subscription(Twist, self.cmd_vel_topic,
                                 self.cmd_vel_callback, 10)
        self.thruster_pub = self.create_publisher(
            Float64MultiArray, self.thruster_topic, 10)
        self.servo_pub = self.create_publisher(
            JointState, self.servo_topic, 10)
        self.esc_pub = self.create_publisher(
            Float64MultiArray, self.esc_topic, 10)
        self.servo_pulse_pub = self.create_publisher(
            Float64MultiArray, self.servo_pulse_topic, 10)

        self.create_timer(1.0 / max(self.publish_rate, 1.0), self.publish)
        self.get_logger().info(
            f'Thruster controller ready: {self.cmd_vel_topic} -> '
            f'{self.thruster_topic} (4 thrusters) + {self.servo_topic} '
            f'(4 servos); pulse widths on {self.esc_topic} / '
            f'{self.servo_pulse_topic}')

    # ------------------------------------------------------------------ input

    def cmd_vel_callback(self, msg):
        """Normalize a REP-103 body twist into [-1, 1] body commands."""
        linear = msg.linear
        angular = msg.angular

        surge = self.normalize(linear.x, self.max_surge)
        sway = self.normalize(linear.y, self.max_sway)
        heave = self.normalize(linear.z, self.max_heave)
        yaw = self.normalize(angular.z, self.max_yaw)
        # REP-103 roll shares the x axis with the body frame; REP-103 pitch
        # is about +y (port) while the body frame is about +y (starboard),
        # so its sign flips.
        roll = self.normalize(angular.x, self.max_roll)
        pitch = -self.normalize(angular.y, self.max_pitch)

        self.command = (surge, sway, heave, yaw, roll, pitch)
        self.last_cmd = self.get_clock().now()

    def normalize(self, value, limit):
        if not math.isfinite(value) or limit <= 0.0:
            return 0.0
        return max(-1.0, min(1.0, value / limit))

    # ----------------------------------------------------------------- output

    def publish(self):
        now = self.get_clock().now()
        timed_out = (self.last_cmd is None
                     or (now - self.last_cmd).nanoseconds * 1e-9
                     > self.cmd_vel_timeout)
        command = ((0.0,) * 6 if timed_out else self.command)

        setpoints, angles = allocate(
            *command, roll_pitch_gain=self.roll_pitch_gain)
        setpoints, angles = make_continuous(setpoints, angles, self.last_angles)
        self.last_angles = angles

        msg = Float64MultiArray()
        msg.data = setpoints
        self.thruster_pub.publish(msg)

        joints = JointState()
        joints.header.stamp = now.to_msg()
        joints.name = list(self.joint_names)
        joints.position = angles
        self.servo_pub.publish(joints)

        if self.publish_esc:
            esc = Float64MultiArray()
            esc.data = [esc_pulse_us(v) for v in setpoints]
            self.esc_pub.publish(esc)

        # The board takes the servo command as 0..pi; the joint angle is the
        # deviation from the CAD pose, so pi/2 is neutral.
        servo = Float64MultiArray()
        servo.data = [duty_to_us(servo_duty(SERVO_MIDDLE + a)) for a in angles]
        self.servo_pulse_pub.publish(servo)


def main(args=None):
    rclpy.init(args=args)
    node = ThrusterController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
