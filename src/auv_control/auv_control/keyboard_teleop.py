"""Terminal keyboard teleoperation for the hybrid AUV.

Publishes a REP-103 body velocity command on ``cmd_vel``; run
``thruster_controller`` (``auv_control.launch.py``) alongside it to drive the
thrusters:

    w / s : surge forward / reverse
    a / d : sway left / right
    r / f : heave up / down
    q / e : yaw left / right
    space : all stop
    + / - : increase / decrease the speed scale
    Ctrl-C: quit (thrusters are commanded to zero)

The command is latched: it keeps being published at ``publish_rate`` until a
key changes it or the speed scale is adjusted, so a single key press moves the
vehicle continuously and ``thruster_controller`` does not time out.
"""

import os
import select
import sys
import termios
import tty

from geometry_msgs.msg import Twist
import rclpy
from rclpy.logging import get_logger
from rclpy.node import Node

HELP = __doc__.split('\n\n', 2)[1]

# key -> (state attribute, sign, description)
KEYMAP = {
    'w': ('surge', 1.0, 'surge forward'),
    's': ('surge', -1.0, 'surge reverse'),
    'a': ('sway', 1.0, 'sway left'),
    'd': ('sway', -1.0, 'sway right'),
    'r': ('heave', 1.0, 'heave up'),
    'f': ('heave', -1.0, 'heave down'),
    'q': ('yaw', 1.0, 'yaw left'),
    'e': ('yaw', -1.0, 'yaw right'),
}


class KeyboardTeleop(Node):

    def __init__(self):
        super().__init__('keyboard_teleop')

        self.cmd_vel_topic = self.declare_parameter(
            'cmd_vel_topic', 'cmd_vel').value
        self.publish_rate = float(
            self.declare_parameter('publish_rate', 20.0).value)
        self.surge_speed = float(
            self.declare_parameter('surge_speed', 0.4).value)
        self.sway_speed = float(
            self.declare_parameter('sway_speed', 0.3).value)
        self.heave_speed = float(
            self.declare_parameter('heave_speed', 0.3).value)
        self.yaw_speed = float(
            self.declare_parameter('yaw_speed', 0.4).value)
        self.speed_step = float(
            self.declare_parameter('speed_step', 0.1).value)
        self.min_scale = float(
            self.declare_parameter('min_scale', 0.1).value)
        # 2x of 0.4 m/s is still below thruster_controller's 1.0 m/s
        # saturation, so the scale has room to speed up and slow down.
        self.max_scale = float(
            self.declare_parameter('max_scale', 2.0).value)

        self.surge = 0.0
        self.sway = 0.0
        self.heave = 0.0
        self.yaw = 0.0
        self.scale = 1.0

        self.pub = self.create_publisher(Twist, self.cmd_vel_topic, 10)

        self.stdin_fd = None
        self.owns_stdin_fd = False
        self.terminal_settings = None
        self.enter_raw_mode()

        self.create_timer(1.0 / max(self.publish_rate, 1.0), self.update)
        self.get_logger().info(
            f'Keyboard teleop ready: publishing {self.cmd_vel_topic} at '
            f'{self.publish_rate:.0f} Hz\n{HELP}')

    # -------------------------------------------------------------- terminal

    def enter_raw_mode(self):
        """Put the controlling terminal in cbreak mode for single-key reads."""
        if sys.stdin.isatty():
            self.stdin_fd = sys.stdin.fileno()
        else:
            # Under `ros2 launch` stdin is not the terminal, but the process
            # still has a controlling terminal we can read from.
            try:
                self.stdin_fd = os.open('/dev/tty', os.O_RDONLY)
            except OSError as exc:
                raise RuntimeError(
                    'keyboard_teleop needs an interactive terminal '
                    '(stdin is not a tty and /dev/tty cannot be opened)'
                ) from exc
            self.owns_stdin_fd = True
        try:
            self.terminal_settings = termios.tcgetattr(self.stdin_fd)
        except termios.error as exc:
            raise RuntimeError(
                'keyboard_teleop could not configure the terminal') from exc
        # TCSANOW instead of the default TCSAFLUSH: keys typed while the node
        # was starting are handled on the first tick instead of discarded.
        tty.setcbreak(self.stdin_fd, termios.TCSANOW)

    def leave_raw_mode(self):
        if self.terminal_settings is not None:
            termios.tcsetattr(self.stdin_fd, termios.TCSADRAIN,
                              self.terminal_settings)
            self.terminal_settings = None
        if self.owns_stdin_fd:
            os.close(self.stdin_fd)
            self.owns_stdin_fd = False

    def read_key(self):
        """Return one pending key press, or None if nothing was typed."""
        if not select.select([self.stdin_fd], [], [], 0.0)[0]:
            return None
        try:
            data = os.read(self.stdin_fd, 1)
        except OSError:
            return None
        return data.decode('utf-8', errors='ignore') or None

    # --------------------------------------------------------------- control

    def handle_key(self, key):
        if key in KEYMAP:
            axis, sign, label = KEYMAP[key]
            setattr(self, axis, sign * getattr(self, f'{axis}_speed'))
            self.get_logger().info(f'{label} ({self.scale:.1f}x)')
        elif key == ' ':
            self.stop()
            self.get_logger().info('stop')
        elif key in ('+', '='):
            self.scale = min(self.max_scale, self.scale + self.speed_step)
            self.get_logger().info(f'speed scale {self.scale:.1f}x')
        elif key in ('-', '_'):
            self.scale = max(self.min_scale, self.scale - self.speed_step)
            self.get_logger().info(f'speed scale {self.scale:.1f}x')

    def stop(self):
        self.surge = 0.0
        self.sway = 0.0
        self.heave = 0.0
        self.yaw = 0.0

    def publish(self):
        msg = Twist()
        msg.linear.x = self.surge * self.scale
        msg.linear.y = self.sway * self.scale
        msg.linear.z = self.heave * self.scale
        msg.angular.z = self.yaw * self.scale
        self.pub.publish(msg)

    def update(self):
        key = self.read_key()
        if key is not None:
            self.handle_key(key)
        self.publish()

    # -------------------------------------------------------------- shutdown

    def shutdown(self):
        """Command zero a few times so the controller stops the thrusters."""
        self.stop()
        if rclpy.ok():
            for _ in range(3):
                self.publish()
            self.get_logger().info('Keyboard teleop stopped')
        self.leave_raw_mode()


def main(args=None):
    rclpy.init(args=args)
    try:
        node = KeyboardTeleop()
    except RuntimeError as exc:
        get_logger('keyboard_teleop').error(str(exc))
        rclpy.try_shutdown()
        return 1
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
