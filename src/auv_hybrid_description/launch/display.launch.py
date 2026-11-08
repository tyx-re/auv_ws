"""Show the AUV URDF in RViz2."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory('auv_hybrid_description')
    urdf = os.path.join(pkg, 'urdf', 'auv_hybrid.urdf')
    rviz = os.path.join(pkg, 'rviz', 'auv_hybrid.rviz')

    with open(urdf) as f:
        robot_description = f.read()

    return LaunchDescription([
        Node(package='robot_state_publisher',
             executable='robot_state_publisher',
             name='robot_state_publisher',
             output='screen',
             parameters=[{'robot_description': robot_description,
                          'use_sim_time': False}]),
        Node(package='rviz2', executable='rviz2', name='rviz2',
             output='screen',
             arguments=['-d', rviz]),
    ])
