"""Start the optional RealSense D456 realsense-ros emulation bridge.

The default workflow uses Stonefish's raw
``/stonefish_ros2/GIRONA500/d456/...`` topics instead, so this node is not
started by ``d456_sim.launch.py``.  Launch it explicitly only when a
realsense-ros ``/camera/...`` interface is required.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    robot_name = LaunchConfiguration('robot_name')
    camera_name = LaunchConfiguration('camera_name')
    parent_frame = LaunchConfiguration('parent_frame')
    publish_static_tf = LaunchConfiguration('publish_static_tf')
    lazy_publish = LaunchConfiguration('lazy_publish')
    threads = LaunchConfiguration('threads')
    stats_period = LaunchConfiguration('stats_period')

    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_name', default_value='GIRONA500',
            description='Robot name used by the Stonefish scene.'),
        DeclareLaunchArgument(
            'camera_name', default_value='camera',
            description='Namespace and TF prefix, as in realsense-ros.'),
        DeclareLaunchArgument(
            'parent_frame', default_value='',
            description='Parent of camera_link '
                        '(default <robot_name>/Vehicle).'),
        DeclareLaunchArgument(
            'publish_static_tf', default_value='true',
            description='Publish the realsense-ros TF tree.'),
        DeclareLaunchArgument(
            'lazy_publish', default_value='true',
            description='Skip conversion/publishing of streams without '
                        'subscribers.'),
        DeclareLaunchArgument(
            'threads', default_value='4',
            description='Executor threads used for the image callbacks.'),
        DeclareLaunchArgument(
            'stats_period', default_value='0.0',
            description='Log rx/tx and callback timings every N seconds '
                        '(0 disables the diagnostics).'),
        Node(
            package='d456_sim_bridge',
            executable='d456_sim_bridge',
            name='d456_sim_bridge',
            output='screen',
            parameters=[{
                'robot_name': robot_name,
                'camera_name': camera_name,
                'parent_frame': parent_frame,
                'publish_static_tf': publish_static_tf,
                'lazy_publish': lazy_publish,
                'threads': threads,
                'stats_period': stats_period,
            }],
        ),
    ])
