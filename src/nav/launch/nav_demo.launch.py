"""Start the Stonefish underwater world with the thruster controller and
navigator.

The navigator publishes ``cmd_vel``; ``auv_control`` allocates it to the six
thrusters and converts it with the AUV-v5 board ESC mapping.  Currents are
left disabled by default during the navigation demo; override
``currents_enable_delay`` with a smaller value to switch them on earlier.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('stonefish_ros2'), 'launch',
            'underwater_vln.launch.py'])),
        launch_arguments={
            'currents_enable_delay': LaunchConfiguration('currents_enable_delay'),
        }.items(),
    )

    controller = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('auv_control'), 'launch',
            'auv_control.launch.py'])),
    )

    navigator = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('nav'), 'launch', 'nav.launch.py'])),
        launch_arguments={
            'waypoints': LaunchConfiguration('waypoints'),
            'max_surge': LaunchConfiguration('max_surge'),
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'waypoints',
            default_value='[3.0, 0.0, 2.0, 6.0, 2.0, 2.0]',
            description='Flat [x, y, depth, ...] mission in NED metres.'),
        DeclareLaunchArgument(
            'max_surge', default_value='0.7'),
        DeclareLaunchArgument(
            'currents_enable_delay', default_value='300.0',
            description='Seconds before enabling currents; 300 keeps them off '
                        'for the whole demo.'),
        DeclareLaunchArgument(
            'nav_start_delay', default_value='12.0',
            description='Seconds to wait for the simulator before navigating.'),
        sim,
        controller,
        TimerAction(
            period=LaunchConfiguration('nav_start_delay'),
            actions=[navigator],
        ),
    ])
