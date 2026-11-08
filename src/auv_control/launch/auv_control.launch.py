"""Start the thruster controller that drives the Stonefish AUV.

With ``hold_position:=true`` (the default) manual ``cmd_vel`` commands are
routed through ``station_keeping``, which forwards them to the thrusters while
they keep arriving and, once they stop for ``manual_timeout``, holds the
vehicle at its current pose using the Stonefish odometry.  Set
``hold_position:=false`` to connect ``cmd_vel`` straight to the thruster
controller.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

# Internal topic produced by station_keeping and consumed by the controller.
HOLD_CMD_TOPIC = 'cmd_vel_hold'


def generate_launch_description():
    cmd_vel_topic = LaunchConfiguration('cmd_vel_topic')
    thruster_topic = LaunchConfiguration('thruster_topic')
    servo_topic = LaunchConfiguration('servo_topic')
    hold_position = LaunchConfiguration('hold_position')

    def float_arg(name):
        return ParameterValue(LaunchConfiguration(name), value_type=float)

    thruster_parameters = {
        'thruster_topic': thruster_topic,
        'servo_topic': servo_topic,
        'max_surge': float_arg('max_surge'),
        'max_sway': float_arg('max_sway'),
        'max_heave': float_arg('max_heave'),
        'max_yaw': float_arg('max_yaw'),
    }

    thruster_controller = Node(
        package='auv_control',
        executable='thruster_controller',
        name='thruster_controller',
        output='screen',
        condition=UnlessCondition(hold_position),
        parameters=[{'cmd_vel_topic': cmd_vel_topic, **thruster_parameters}],
    )

    thruster_controller_hold = Node(
        package='auv_control',
        executable='thruster_controller',
        name='thruster_controller',
        output='screen',
        condition=IfCondition(hold_position),
        parameters=[{'cmd_vel_topic': HOLD_CMD_TOPIC, **thruster_parameters}],
    )

    station_keeping = Node(
        package='auv_control',
        executable='station_keeping',
        name='station_keeping',
        output='screen',
        condition=IfCondition(hold_position),
        parameters=[{
            'odom_topic': LaunchConfiguration('odom_topic'),
            'cmd_vel_in_topic': cmd_vel_topic,
            'cmd_vel_topic': HOLD_CMD_TOPIC,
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
            'max_surge': float_arg('max_surge'),
            'max_sway': float_arg('max_sway'),
            'max_heave': float_arg('max_heave'),
            'max_yaw': float_arg('max_yaw'),
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'cmd_vel_topic', default_value='cmd_vel',
            description='Body velocity command (geometry_msgs/Twist); with '
                        'hold_position it is the manual input to '
                        'station_keeping.'),
        DeclareLaunchArgument(
            'thruster_topic',
            default_value='/stonefish_ros2/GIRONA500/thrusters',
            description='Stonefish thruster setpoints.'),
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

        # Station keeping.  A hold_* value of "nan" (the default) means the
        # pose the vehicle has when the controller first receives odometry.
        DeclareLaunchArgument(
            'hold_position', default_value='true',
            description='Hold the pose with closed-loop odometry feedback.'),
        DeclareLaunchArgument(
            'odom_topic',
            default_value='/stonefish_ros2/GIRONA500/odometry',
            description='Stonefish odometry used for the hold.'),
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
            description='Position integral gain [1/s^2]; 0 disables it.'),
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

        thruster_controller,
        thruster_controller_hold,
        station_keeping,
    ])
