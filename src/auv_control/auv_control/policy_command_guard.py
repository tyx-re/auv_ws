"""Safety/continuity wrapper between a policy and the Stonefish thrusters.

The VLA policy predicts 4 duct angles and 4 normalised thruster commands at
10 Hz.  Publishing them straight to the simulator causes two problems:

* the same physical duct direction can be encoded as ``angle`` or
  ``angle +- pi`` with the thruster command flipped, so consecutive chunks can
  command a half-turn swing;
* inference takes 0.5-2 s while a chunk is only 1.6 s, so commands arrive in
  bursts and must not be zeroed between them.

This node owns the final command path:

* ``make_continuous`` (the controller's own equivalent-angle resolver),
* per-axis rate limiting (servo [rad/s], thruster [1/s]),
* an optional first-order filter,
* a hold window: commands are held for ``timeout`` s before ramping to zero.

Inputs : ``/policy/servos`` (JointState), ``/policy/thrusters`` (Float64MultiArray)
Outputs: ``<robot>/servos``, ``<robot>/thrusters`` (same as thruster_controller)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from auv_control.allocation import JOINT_NAMES, make_continuous


def _ordered_joints(msg):
    pos = [0.0] * len(JOINT_NAMES)
    n = min(len(msg.name), len(msg.position))
    for k in range(n):
        short = msg.name[k].split('/')[-1]
        if short in JOINT_NAMES:
            pos[JOINT_NAMES.index(short)] = float(msg.position[k])
    return pos


class PolicyCommandGuard(Node):

    def __init__(self):
        super().__init__('policy_command_guard')
        self.robot = self.declare_parameter(
            'robot_name', 'GIRONA500').value
        self.rate = float(self.declare_parameter('rate', 50.0).value)
        self.timeout = float(self.declare_parameter('timeout', 0.6).value)
        self.max_angle_rate = float(
            self.declare_parameter('max_angle_rate', 2.0).value)
        self.max_pwm_rate = float(
            self.declare_parameter('max_pwm_rate', 3.0).value)
        self.alpha = float(self.declare_parameter('alpha', 1.0).value)
        self.angle_limit = float(
            self.declare_parameter('angle_limit', 1.5).value)

        policy_servo = self.declare_parameter(
            'policy_servo_topic', '/policy/servos').value
        policy_thruster = self.declare_parameter(
            'policy_thruster_topic', '/policy/thrusters').value
        servo_topic = self.declare_parameter(
            'servo_topic', f'/stonefish_ros2/{self.robot}/servos').value
        thruster_topic = self.declare_parameter(
            'thruster_topic', f'/stonefish_ros2/{self.robot}/thrusters').value

        self.raw_angles = None
        self.raw_pwm = None
        self.target_angles = [0.0] * len(JOINT_NAMES)
        self.target_pwm = [0.0] * len(JOINT_NAMES)
        self.out_angles = [0.0] * len(JOINT_NAMES)
        self.out_pwm = [0.0] * len(JOINT_NAMES)
        self.last_cmd_time = 0.0
        self.zero_since = None
        self._log_time = 0.0

        self.create_subscription(
            JointState, policy_servo, self.on_policy_servo, 10)
        self.create_subscription(
            Float64MultiArray, policy_thruster, self.on_policy_thruster, 10)

        self.servo_pub = self.create_publisher(JointState, servo_topic, 10)
        self.thruster_pub = self.create_publisher(
            Float64MultiArray, thruster_topic, 10)

        self.create_timer(1.0 / max(self.rate, 1.0), self.tick)
        self.get_logger().info(
            f'policy_command_guard: {policy_servo} + {policy_thruster} -> '
            f'{servo_topic} + {thruster_topic}; rate={self.rate} Hz, '
            f'angle_rate={self.max_angle_rate} rad/s, '
            f'pwm_rate={self.max_pwm_rate}/s, timeout={self.timeout}s')

    # ------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_policy_servo(self, msg):
        self.raw_angles = _ordered_joints(msg)
        self._maybe_update()

    def on_policy_thruster(self, msg):
        self.raw_pwm = [float(v) for v in msg.data[:len(JOINT_NAMES)]]
        self._maybe_update()

    def _maybe_update(self):
        if self.raw_angles is None or self.raw_pwm is None:
            return
        if len(self.raw_pwm) < len(JOINT_NAMES):
            return
        pwm, angles = make_continuous(
            self.raw_pwm, self.raw_angles, self.out_angles)
        self.target_pwm = [max(-1.0, min(1.0, v)) for v in pwm]
        self.target_angles = [max(-self.angle_limit,
                                  min(self.angle_limit, v)) for v in angles]
        self.last_cmd_time = self.now()
        self.zero_since = None

    def tick(self):
        now = self.now()
        if self.last_cmd_time == 0.0 or now - self.last_cmd_time > self.timeout:
            self.target_pwm = [0.0] * len(JOINT_NAMES)
            self.target_angles = [0.0] * len(JOINT_NAMES)
            if self.zero_since is None:
                self.zero_since = now

        dt = 1.0 / max(self.rate, 1.0)
        step_angle = self.max_angle_rate * dt
        step_pwm = self.max_pwm_rate * dt
        for i in range(len(JOINT_NAMES)):
            ta = self.target_angles[i]
            if self.alpha < 1.0:
                ta = self.alpha * ta + (1.0 - self.alpha) * self.out_angles[i]
            delta = max(-step_angle, min(step_angle, ta - self.out_angles[i]))
            self.out_angles[i] = max(
                -self.angle_limit,
                min(self.angle_limit, self.out_angles[i] + delta))

            tp = self.target_pwm[i]
            if self.alpha < 1.0:
                tp = self.alpha * tp + (1.0 - self.alpha) * self.out_pwm[i]
            delta = max(-step_pwm, min(step_pwm, tp - self.out_pwm[i]))
            self.out_pwm[i] = max(-1.0, min(1.0, self.out_pwm[i] + delta))

        joints = JointState()
        joints.header.stamp = self.get_clock().now().to_msg()
        joints.name = [f'{self.robot}/{n}' for n in JOINT_NAMES]
        joints.position = [float(v) for v in self.out_angles]
        self.servo_pub.publish(joints)

        msg = Float64MultiArray()
        msg.data = [float(v) for v in self.out_pwm]
        self.thruster_pub.publish(msg)

        if now - self._log_time > 2.0:
            self._log_time = now
            idle = now - self.last_cmd_time if self.last_cmd_time else 999.0
            self.get_logger().info(
                f'guard idle={idle:.2f}s out_pwm={[round(v, 2) for v in self.out_pwm]} '
                f'out_angle={[round(v, 2) for v in self.out_angles]}')


def main(args=None):
    rclpy.init(args=args)
    node = PolicyCommandGuard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
