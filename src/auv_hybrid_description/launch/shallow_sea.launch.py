"""Launch Stonefish with the shallow-sea sand + mine scenario.

The scenario (``shallow_sea.scn``) still includes ``auv_hybrid.scn`` and all
of the robot meshes, which Stonefish resolves against the data directory, so
``simulation_data`` must stay pointed at ``sim_data/underwater_test``.

Runs the same node as stonefish_ros2/launch/stonefish_simulator.launch.py,
without the ocean-current timer of the stock underwater_vln launch (this
scenario defines no currents).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    simulation_data = LaunchConfiguration('simulation_data')
    scenario_desc = LaunchConfiguration('scenario_desc')
    simulation_rate = LaunchConfiguration('simulation_rate')
    window_res_x = LaunchConfiguration('window_res_x')
    window_res_y = LaunchConfiguration('window_res_y')
    rendering_quality = LaunchConfiguration('rendering_quality')

    return LaunchDescription([
        # The desktop container preloads an interposer that breaks pluginlib /
        # image_transport static initialisation when the simulator starts.
        SetEnvironmentVariable('LD_PRELOAD', ''),

        DeclareLaunchArgument(
            'simulation_data',
            default_value='/home/tyx/ros2_ws/sim_data/underwater_test',
            description='Directory holding auv_hybrid.scn and the robot meshes.'),
        DeclareLaunchArgument(
            'scenario_desc',
            default_value='/home/tyx/ros2_ws/sim_data/underwater_test/shallow_sea.scn',
            description='Shallow-sea scenario.'),
        DeclareLaunchArgument('simulation_rate', default_value='200.0'),
        DeclareLaunchArgument('window_res_x', default_value='1200'),
        DeclareLaunchArgument('window_res_y', default_value='900'),
        DeclareLaunchArgument('rendering_quality', default_value='high'),

        Node(
            package='stonefish_ros2',
            executable='stonefish_simulator',
            namespace='stonefish_ros2',
            name='stonefish_simulator',
            arguments=[simulation_data, scenario_desc, simulation_rate,
                       window_res_x, window_res_y, rendering_quality],
            output='screen',
        ),
    ])
