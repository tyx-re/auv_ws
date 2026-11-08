from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess,
                            SetEnvironmentVariable, TimerAction)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    simulation_data = LaunchConfiguration('simulation_data')
    scenario_desc = LaunchConfiguration('scenario_desc')
    simulation_rate = LaunchConfiguration('simulation_rate')
    window_res_x = LaunchConfiguration('window_res_x')
    window_res_y = LaunchConfiguration('window_res_y')
    rendering_quality = LaunchConfiguration('rendering_quality')
    currents_enable_delay = LaunchConfiguration('currents_enable_delay')

    simulation_data_arg = DeclareLaunchArgument(
        'simulation_data',
        default_value='/home/tyx/ros2_ws/sim_data/underwater_test',
        description='Directory with the scenario resources (meshes, textures, shaders).'
    )

    scenario_desc_arg = DeclareLaunchArgument(
        'scenario_desc',
        default_value='/home/tyx/ros2_ws/sim_data/underwater_test/underwater_vln.scn',
        description='Underwater scenario with one Girona500 AUV and a forward-looking camera.'
    )

    simulation_rate_arg = DeclareLaunchArgument(
        'simulation_rate',
        default_value='200.0'
    )

    window_res_x_arg = DeclareLaunchArgument(
        'window_res_x',
        default_value='1200'
    )

    window_res_y_arg = DeclareLaunchArgument(
        'window_res_y',
        default_value='900'
    )

    rendering_quality_arg = DeclareLaunchArgument(
        'rendering_quality',
        default_value='high'
    )

    # Ocean currents defined in the scenario are inactive until explicitly enabled.
    # This service call has to wait until the simulator has finished loading.
    currents_enable_delay_arg = DeclareLaunchArgument(
        'currents_enable_delay',
        default_value='15.0',
        description='Seconds to wait before enabling ocean currents (uniform + jet).'
    )

    enable_currents = TimerAction(
        period=currents_enable_delay,
        actions=[
            ExecuteProcess(
                cmd=['ros2', 'service', 'call', '/stonefish_ros2/enable_currents',
                     'std_srvs/srv/Trigger', '{}'],
                output='screen',
            )
        ],
    )

    stonefish_simulator_node = Node(
        package='stonefish_ros2',
        executable='stonefish_simulator',
        namespace='stonefish_ros2',
        name='stonefish_simulator',
        arguments=[simulation_data, scenario_desc, simulation_rate,
                   window_res_x, window_res_y, rendering_quality],
        output='screen',
    )

    # The container desktop preloads /usr/lib/selkies_joystick_interposer.so,
    # which interposes open/openat/read. Those wrappers break file reads made
    # during C++ static initialization, so library (pluginlib) static state is
    # built from empty files: image_transport's plugin loader ends up with zero
    # transports ("No plugins found!") and the simulator aborts when it creates
    # the camera publisher. Clear LD_PRELOAD for the processes started here.
    clear_ld_preload = SetEnvironmentVariable('LD_PRELOAD', '')

    return LaunchDescription([
        clear_ld_preload,
        simulation_data_arg,
        scenario_desc_arg,
        simulation_rate_arg,
        window_res_x_arg,
        window_res_y_arg,
        rendering_quality_arg,
        currents_enable_delay_arg,
        stonefish_simulator_node,
        enable_currents,
    ])
