"""Start the closed-loop motion-control chain for the Stonefish AUV.

The chain is a cascade:

    cmd_vel -> station_keeping -> cmd_vel_hold -> velocity_loop
            -> cmd_vel_tracked -> thruster_controller
            -> thruster_setpoints -> thruster_speed_loop
            -> Stonefish thrusters (and esc_pulse_us)

``station_keeping`` is the pose outer loop.  It forwards manual ``cmd_vel``
commands while they keep arriving and, once they stop for ``manual_timeout``,
holds the vehicle at its current pose using the odometry.  With
``hold_position:=false`` it only relays (it is still in the path so the topic
layout does not change).

``velocity_loop`` is the body-velocity inner loop: it compares the command
with the velocity measured by the odometry and corrects it, so the outer loop
no longer has to compensate for drag and buoyancy.  Set
``velocity_loop_enabled:=false`` to get the old feedforward behaviour.

``thruster_speed_loop`` is the actuator loop: it closes a PI on the per-duct
``rpm`` telemetry and also produces the ESC pulse widths.  Set
``thruster_speed_loop_enabled:=false`` to send the allocated setpoints
straight to the simulator.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# Internal topics of the cascade.
HOLD_CMD_TOPIC = 'cmd_vel_hold'
TRACKED_CMD_TOPIC = 'cmd_vel_tracked'
SETPOINT_TOPIC = 'thruster_setpoints'


def generate_launch_description():
    cmd_vel_topic = LaunchConfiguration('cmd_vel_topic')
    thruster_topic = LaunchConfiguration('thruster_topic')
    servo_topic = LaunchConfiguration('servo_topic')
    thruster_state_topic = LaunchConfiguration('thruster_state_topic')
    odom_topic = LaunchConfiguration('odom_topic')
    odom_twist_frame = LaunchConfiguration('odom_twist_frame')

    def float_arg(name):
        return ParameterValue(LaunchConfiguration(name), value_type=float)

    def bool_arg(name):
        return ParameterValue(LaunchConfiguration(name), value_type=bool)

    pose_limits = {
        'max_surge': float_arg('max_surge'),
        'max_sway': float_arg('max_sway'),
        'max_heave': float_arg('max_heave'),
        'max_yaw': float_arg('max_yaw'),
    }
    speed_limits = {
        **pose_limits,
        'max_roll': float_arg('max_roll'),
        'max_pitch': float_arg('max_pitch'),
    }

    # Allocates the tracked velocity command to duct setpoints and angles.
    # ESC pulses are produced by thruster_speed_loop from the final command.
    thruster_controller = Node(
        package='auv_control',
        executable='thruster_controller',
        name='thruster_controller',
        output='screen',
        parameters=[{
            'cmd_vel_topic': TRACKED_CMD_TOPIC,
            'thruster_topic': SETPOINT_TOPIC,
            'servo_topic': servo_topic,
            'publish_esc': False,
            'roll_pitch_gain': float_arg('roll_pitch_gain'),
            **speed_limits,
        }],
    )

    # Pose outer loop; relays when hold_position is false.
    station_keeping = Node(
        package='auv_control',
        executable='station_keeping',
        name='station_keeping',
        output='screen',
        parameters=[{
            'odom_topic': odom_topic,
            'odom_twist_frame': odom_twist_frame,
            'cmd_vel_in_topic': cmd_vel_topic,
            'cmd_vel_topic': HOLD_CMD_TOPIC,
            'enabled': bool_arg('hold_position'),
            'hold_x': float_arg('hold_x'),
            'hold_y': float_arg('hold_y'),
            'hold_z': float_arg('hold_z'),
            'hold_yaw': float_arg('hold_yaw'),
            'retarget_on_manual': ParameterValue(
                LaunchConfiguration('retarget_on_manual'), value_type=bool),
            'manual_timeout': float_arg('manual_timeout'),
            'kp_pos': float_arg('kp_pos'),
            'kd_pos': float_arg('kd_pos'),
            'ki_pos': float_arg('ki_pos'),
            'kp_yaw': float_arg('kp_yaw'),
            'kd_yaw': float_arg('kd_yaw'),
            'position_deadband': float_arg('position_deadband'),
            'yaw_deadband': float_arg('yaw_deadband'),
            'command_filter': float_arg('command_filter'),
            **pose_limits,
        }],
    )

    # Body-velocity inner loop.
    velocity_loop = Node(
        package='auv_control',
        executable='velocity_loop',
        name='velocity_loop',
        output='screen',
        parameters=[{
            'cmd_vel_in_topic': HOLD_CMD_TOPIC,
            'cmd_vel_out_topic': TRACKED_CMD_TOPIC,
            'odom_topic': odom_topic,
            'odom_twist_frame': odom_twist_frame,
            'enabled': bool_arg('velocity_loop_enabled'),
            'kp_linear': float_arg('kp_linear'),
            'ki_linear': float_arg('ki_linear'),
            'kp_roll': float_arg('kp_roll'),
            'ki_roll': float_arg('ki_roll'),
            'kp_pitch': float_arg('kp_pitch'),
            'ki_pitch': float_arg('ki_pitch'),
            'kp_angular': float_arg('kp_angular'),
            'ki_angular': float_arg('ki_angular'),
            'integral_limit': float_arg('velocity_integral_limit'),
            'command_filter': float_arg('velocity_command_filter'),
            **speed_limits,
        }],
    )

    # Per-thruster rotor-speed inner loop; owns the final actuator topics.
    thruster_speed_loop = Node(
        package='auv_control',
        executable='thruster_speed_loop',
        name='thruster_speed_loop',
        output='screen',
        parameters=[{
            'setpoint_topic': SETPOINT_TOPIC,
            'thruster_state_topic': thruster_state_topic,
            'thruster_topic': thruster_topic,
            'esc_pulse_topic': 'esc_pulse_us',
            'enabled': bool_arg('thruster_speed_loop_enabled'),
            'max_rpm': float_arg('max_rpm'),
            'kp': float_arg('rpm_kp'),
            'ki': float_arg('rpm_ki'),
            'integral_limit': float_arg('rpm_integral_limit'),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'cmd_vel_topic', default_value='cmd_vel',
            description='Body velocity command (geometry_msgs/Twist), the '
                        'manual input to station_keeping.'),
        DeclareLaunchArgument(
            'thruster_topic',
            default_value='/stonefish_ros2/GIRONA500/thrusters',
            description='Stonefish thruster setpoints (final, after the '
                        'speed loop).'),
        DeclareLaunchArgument(
            'thruster_state_topic',
            default_value='/stonefish_ros2/GIRONA500/thruster_states',
            description='Stonefish thruster telemetry (setpoint, rpm, thrust, '
                        'torque) used as speed-loop feedback.'),
        DeclareLaunchArgument(
            'servo_topic',
            default_value='/stonefish_ros2/GIRONA500/servos',
            description='Stonefish duct servo joint setpoints.'),
        DeclareLaunchArgument(
            'max_surge', default_value='1.0',
            description='Surge speed [m/s] at which the thrusters saturate.'),
        DeclareLaunchArgument(
            'max_sway', default_value='0.5',
            description='Sway speed [m/s] at which the thrusters saturate.'),
        DeclareLaunchArgument(
            'max_heave', default_value='1.0',
            description='Heave speed [m/s] at which the thrusters saturate.'),
        DeclareLaunchArgument(
            'max_yaw', default_value='1.0',
            description='Yaw rate [rad/s] at which the thrusters saturate.'),
        DeclareLaunchArgument(
            'max_roll', default_value='2.0',
            description='Roll rate [rad/s] at which the differential thrust '
                        'saturates.'),
        DeclareLaunchArgument(
            'max_pitch', default_value='2.0',
            description='Pitch rate [rad/s] at which the differential thrust '
                        'saturates.'),
        DeclareLaunchArgument(
            'roll_pitch_gain', default_value='0.5',
            description='Differential vertical command per full-scale roll '
                        'or pitch demand; sets the roll/pitch authority.'),

        # Station keeping (pose outer loop).
        DeclareLaunchArgument(
            'hold_position', default_value='true',
            description='Hold the pose with closed-loop odometry feedback; '
                        'false turns station_keeping into a pure relay.'),
        DeclareLaunchArgument(
            'odom_topic',
            default_value='/stonefish_ros2/GIRONA500/odometry',
            description='Odometry used by the pose and velocity loops; point '
                        'it at the DVL/INS dead-reckoning driver on the '
                        'vehicle.'),
        DeclareLaunchArgument(
            'odom_twist_frame', default_value='body_ned',
            description='Body-velocity axes in the odometry twist: body_ned '
                        '(Stonefish, x fwd/y stbd/z down) or body_rep103 '
                        '(x fwd/y port/z up).'),
        DeclareLaunchArgument(
            'hold_x', default_value='nan',
            description='Hold x [m] in the odometry (world NED) frame.'),
        DeclareLaunchArgument(
            'hold_y', default_value='nan',
            description='Hold y [m] in the odometry (world NED) frame.'),
        DeclareLaunchArgument(
            'hold_z', default_value='nan',
            description='Hold z [m] in the odometry (world NED) frame.'),
        DeclareLaunchArgument(
            'hold_yaw', default_value='nan',
            description='Hold yaw [rad] in the odometry (world NED) frame.'),
        DeclareLaunchArgument(
            'retarget_on_manual', default_value='true',
            description='Hold wherever manual control stops, instead of '
                        'returning to the pose captured at start-up.'),
        DeclareLaunchArgument(
            'manual_timeout', default_value='0.5',
            description='Seconds without cmd_vel before the hold takes over.'),
        DeclareLaunchArgument(
            'kp_pos', default_value='0.8',
            description='Position proportional gain [1/s].'),
        DeclareLaunchArgument(
            'kd_pos', default_value='0.4',
            description='Position velocity damping gain [dimensionless].'),
        DeclareLaunchArgument(
            'ki_pos', default_value='0.15',
            description='Position integral gain [1/s^2]; 0 disables it. The '
                        'velocity loop already removes the velocity offset, '
                        'so 0 is a good starting point in cascade mode.'),
        DeclareLaunchArgument(
            'kp_yaw', default_value='0.2',
            description='Heading proportional gain [1/s].'),
        DeclareLaunchArgument(
            'kd_yaw', default_value='0.3',
            description='Heading rate damping gain [dimensionless].'),
        DeclareLaunchArgument(
            'position_deadband', default_value='0.03',
            description='Position error [m] below which no correction is '
                        'commanded.'),
        DeclareLaunchArgument(
            'yaw_deadband', default_value='0.03',
            description='Heading error [rad] below which no correction is '
                        'commanded.'),
        DeclareLaunchArgument(
            'command_filter', default_value='0.2',
            description='First-order smoothing time constant [s] for the '
                        'hold command; 0 disables it.'),

        # Velocity inner loop.
        DeclareLaunchArgument(
            'velocity_loop_enabled', default_value='true',
            description='Close the body-velocity PI on the odometry; false '
                        'makes velocity_loop a feedforward relay.'),
        DeclareLaunchArgument(
            'kp_linear', default_value='1.0',
            description='Velocity loop proportional gain on surge/sway/heave '
                        '[dimensionless].'),
        DeclareLaunchArgument(
            'ki_linear', default_value='2.0',
            description='Velocity loop integral gain on surge/sway/heave '
                        '[1/s]; 0 disables it.'),
        DeclareLaunchArgument(
            'kp_roll', default_value='1.0',
            description='Roll-rate damping gain (rate command per rad/s of '
                        'measured roll rate); 1.5 oscillated under current.'),
        DeclareLaunchArgument(
            'ki_roll', default_value='0.0',
            description='Roll-rate integral gain [1/s]; 0 disables it.'),
        DeclareLaunchArgument(
            'kp_pitch', default_value='1.0',
            description='Pitch-rate damping gain (rate command per rad/s of '
                        'measured pitch rate); 1.5 oscillated under current.'),
        DeclareLaunchArgument(
            'ki_pitch', default_value='0.0',
            description='Pitch-rate integral gain [1/s]; 0 disables it.'),
        DeclareLaunchArgument(
            'kp_angular', default_value='1.0',
            description='Velocity loop proportional gain on yaw rate.'),
        DeclareLaunchArgument(
            'ki_angular', default_value='2.0',
            description='Velocity loop integral gain on yaw rate [1/s].'),
        DeclareLaunchArgument(
            'velocity_integral_limit', default_value='0.3',
            description='Maximum integral contribution to the velocity '
                        'command [same units as the command].'),
        DeclareLaunchArgument(
            'velocity_command_filter', default_value='0.0',
            description='Optional first-order smoothing time constant [s] '
                        'for the velocity loop output; 0 (default) disables '
                        'it. Tested at 0.15 s: it did not reliably reduce the '
                        '~0.8 Hz roll oscillation in simulation.'),

        # Thruster speed loop.
        DeclareLaunchArgument(
            'thruster_speed_loop_enabled', default_value='true',
            description='Close the per-duct rpm PI on thruster_states; false '
                        'forwards the allocated setpoints unchanged.'),
        DeclareLaunchArgument(
            'max_rpm', default_value='4000.0',
            description='Rotor speed at a full-scale setpoint; must match '
                        'max_setpoint of the thruster actuators in the '
                        'scenario.'),
        DeclareLaunchArgument(
            'rpm_kp', default_value='1.5',
            description='Speed loop proportional gain [normalised rpm '
                        'error].'),
        DeclareLaunchArgument(
            'rpm_ki', default_value='6.0',
            description='Speed loop integral gain [1/s]; 0 disables it.'),
        DeclareLaunchArgument(
            'rpm_integral_limit', default_value='0.3',
            description='Maximum integral contribution to the setpoint.'),

        station_keeping,
        velocity_loop,
        thruster_controller,
        thruster_speed_loop,
    ])
