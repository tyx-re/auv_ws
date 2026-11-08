"""Start the waypoint navigator for the hybrid AUV.

The navigator publishes a body velocity command (``cmd_vel``); start
``auv_control`` alongside it to drive the thrusters."""

from typing import List

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    odom_topic = LaunchConfiguration('odom_topic')
    cmd_vel_topic = LaunchConfiguration('cmd_vel_topic')
    goal_topic = LaunchConfiguration('goal_topic')
    path_topic = LaunchConfiguration('path_topic')
    waypoints = LaunchConfiguration('waypoints')
    max_surge = LaunchConfiguration('max_surge')
    max_yaw = LaunchConfiguration('max_yaw')
    max_heave = LaunchConfiguration('max_heave')
    heave_bias = LaunchConfiguration('heave_bias')

    return LaunchDescription([
        DeclareLaunchArgument(
            'odom_topic',
            default_value='/stonefish_ros2/GIRONA500/odometry'),
        DeclareLaunchArgument(
            'cmd_vel_topic', default_value='cmd_vel',
            description='Body velocity command consumed by auv_control.'),
        DeclareLaunchArgument(
            'goal_topic',
            default_value='/stonefish_ros2/GIRONA500/goal_pose'),
        DeclareLaunchArgument(
            'path_topic',
            default_value='/stonefish_ros2/GIRONA500/goal_path'),
        DeclareLaunchArgument(
            'waypoints',
            default_value='[3.0, 0.0, 2.0, 6.0, 2.0, 2.0]',
            description='Flat [x, y, depth, ...] mission in NED metres. '
                        'Use [] to start without a mission.'),
        DeclareLaunchArgument('max_surge', default_value='0.7'),
        DeclareLaunchArgument('max_yaw', default_value='0.8'),
        DeclareLaunchArgument('max_heave', default_value='1.0'),
        DeclareLaunchArgument(
            'heave_bias', default_value='-0.14',
            description='Feedforward heave command compensating buoyancy '
                        '(negative = downward).  Thrust goes as rpm^2, so the '
                        '0.35 N of positive buoyancy needs about 14 % command '
                        'on the four tilt units.'),

        Node(
            package='nav',
            executable='waypoint_navigator',
            name='waypoint_navigator',
            output='screen',
            parameters=[{
                'odom_topic': odom_topic,
                'cmd_vel_topic': cmd_vel_topic,
                'goal_topic': goal_topic,
                'path_topic': path_topic,
                'waypoints': ParameterValue(waypoints, value_type=List[float]),
                'max_surge': ParameterValue(max_surge, value_type=float),
                'max_yaw': ParameterValue(max_yaw, value_type=float),
                'max_heave': ParameterValue(max_heave, value_type=float),
                'heave_bias': ParameterValue(heave_bias, value_type=float),
            }],
        ),
    ])
