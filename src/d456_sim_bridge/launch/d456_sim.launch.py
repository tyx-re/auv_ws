"""Start Stonefish with the D456 scenario.

This launches stonefish_ros2's underwater_vln.launch.py (which loads
underwater_vln.scn -> auv_hybrid.scn).  The D456 data is consumed directly
from the raw Stonefish topics under
``/stonefish_ros2/GIRONA500/d456/``; the realsense-ros bridge that exposes
the derived ``/camera/...`` topics is no longer started automatically.  Run
``ros2 launch d456_sim_bridge d456_sim_bridge.launch.py`` explicitly if that
interface is ever needed.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    simulation_data = LaunchConfiguration('simulation_data')
    scenario_desc = LaunchConfiguration('scenario_desc')
    currents_enable_delay = LaunchConfiguration('currents_enable_delay')

    stonefish_launch = os.path.join(
        get_package_share_directory('stonefish_ros2'), 'launch',
        'underwater_vln.launch.py')

    return LaunchDescription([
        DeclareLaunchArgument(
            'simulation_data',
            default_value='/home/tyx/ros2_ws/sim_data/underwater_test',
            description='Directory with the scenario resources.'),
        DeclareLaunchArgument(
            'scenario_desc',
            default_value=(
                '/home/tyx/ros2_ws/sim_data/underwater_test/'
                'underwater_vln.scn'),
            description='Scenario containing the D456-equipped AUV.'),
        DeclareLaunchArgument(
            'currents_enable_delay', default_value='15.0',
            description='Seconds before the scenario currents are enabled.'),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(stonefish_launch),
            launch_arguments={
                'simulation_data': simulation_data,
                'scenario_desc': scenario_desc,
                'currents_enable_delay': currents_enable_delay,
            }.items(),
        ),
    ])
