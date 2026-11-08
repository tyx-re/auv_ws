"""Drive the AUV from the terminal keyboard.

Publishes ``cmd_vel``; start ``auv_control.launch.py`` as well so the thruster
controller translates it into Stonefish setpoints."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    cmd_vel_topic = LaunchConfiguration('cmd_vel_topic')
    surge_speed = LaunchConfiguration('surge_speed')
    sway_speed = LaunchConfiguration('sway_speed')
    heave_speed = LaunchConfiguration('heave_speed')
    yaw_speed = LaunchConfiguration('yaw_speed')

    return LaunchDescription([
        DeclareLaunchArgument(
            'cmd_vel_topic', default_value='cmd_vel',
            description='Body velocity command (geometry_msgs/Twist).'),
        DeclareLaunchArgument(
            'surge_speed', default_value='0.4',
            description='Forward speed [m/s] commanded by w/s.'),
        DeclareLaunchArgument(
            'sway_speed', default_value='0.3',
            description='Lateral speed [m/s] commanded by a/d.'),
        DeclareLaunchArgument(
            'heave_speed', default_value='0.3',
            description='Vertical speed [m/s] commanded by r/f.'),
        DeclareLaunchArgument(
            'yaw_speed', default_value='0.4',
            description='Yaw rate [rad/s] commanded by q/e.'),

        Node(
            package='auv_control',
            executable='keyboard_teleop',
            name='keyboard_teleop',
            output='screen',
            emulate_tty=True,
            parameters=[{
                'cmd_vel_topic': cmd_vel_topic,
                'surge_speed': ParameterValue(
                    surge_speed, value_type=float),
                'sway_speed': ParameterValue(
                    sway_speed, value_type=float),
                'heave_speed': ParameterValue(
                    heave_speed, value_type=float),
                'yaw_speed': ParameterValue(
                    yaw_speed, value_type=float),
            }],
        ),
    ])
