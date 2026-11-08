"""Start the sonar and D456 noise-injection nodes.

Run it next to the simulator:

    ros2 launch sensor_noise_sim sensor_noise.launch.py

The D456 defaults target the raw Stonefish streams under
``/stonefish_ros2/GIRONA500/d456/``.  It degrades every simulated stream
while leaving the clean topics untouched:

* sonar (FLS/SSS/MSIS): Gamma speckle + Rayleigh reverberation,
* D456 colour and IR images: Gaussian/shot noise, optional turbidity blur
  and marine snow,
* D456 depth: range-dependent noise, dropouts and outliers,
* D456 IMU: white noise, bias random walk and optional vibration.

Point perception nodes at the *_noisy variants (see the package README).
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    def arg(name):
        return LaunchConfiguration(name)

    arguments = [
        # -- Sonar -------------------------------------------------------
        DeclareLaunchArgument(
            'robot_name', default_value='GIRONA500',
            description='Robot name used by the Stonefish scene.'),
        DeclareLaunchArgument(
            'stonefish_namespace', default_value='/stonefish_ros2',
            description='Namespace of the stonefish_ros2 simulator.'),
        DeclareLaunchArgument(
            'sonars', default_value='fls,sss,msis',
            description='Comma-separated sonar names to degrade.'),
        DeclareLaunchArgument(
            'sonar_input_topics', default_value='',
            description='Explicit comma-separated sonar image topics; '
                        'overrides robot_name/sonars when set.'),
        DeclareLaunchArgument(
            'speckle_looks', default_value='4.0',
            description='Speckle looks L: std dev is 1/sqrt(L); 1 is fully '
                        'developed speckle.'),
        DeclareLaunchArgument(
            'speckle_amount', default_value='1.0',
            description='Speckle blend in [0, 1].'),
        DeclareLaunchArgument(
            'speckle_correlation_px', default_value='0.0',
            description='Gaussian speckle grain size in pixels (0 = white).'),
        DeclareLaunchArgument(
            'rayleigh_sigma', default_value='0.03',
            description='Additive Rayleigh clutter scale in normalised '
                        'intensity; mean clutter is 1.253*sigma.'),
        DeclareLaunchArgument(
            'rayleigh_amount', default_value='1.0',
            description='Rayleigh clutter blend in [0, 1].'),
        DeclareLaunchArgument(
            'publish_display', default_value='true',
            description='Publish greenblue RGB display images.'),
        # -- D456 optical ------------------------------------------------
        DeclareLaunchArgument(
            'image_topics',
            default_value='/stonefish_ros2/GIRONA500/d456/color/image_color,'
                          '/stonefish_ros2/GIRONA500/d456/infra1/image_color,'
                          '/stonefish_ros2/GIRONA500/d456/infra2/image_color',
            description='Comma-separated 8-bit image topics to degrade.'),
        DeclareLaunchArgument(
            'gaussian_sigma', default_value='6.0',
            description='Gaussian noise standard deviation in 8-bit levels.'),
        DeclareLaunchArgument(
            'signal_dependent_sigma', default_value='0.4',
            description='Shot-noise coefficient (std = k*sqrt(signal)); '
                        '0 disables it.'),
        DeclareLaunchArgument(
            'turbidity_blur_sigma', default_value='0.0',
            description='Extra Gaussian PSF blur from turbidity, pixels.'),
        DeclareLaunchArgument(
            'marine_snow_count', default_value='0',
            description='Suspended particles per frame (0 disables).'),
        DeclareLaunchArgument(
            'marine_snow_radius_px', default_value='1.2',
            description='Marine-snow particle radius in pixels.'),
        DeclareLaunchArgument(
            'marine_snow_brightness', default_value='70.0',
            description='Marine-snow peak brightness in 8-bit levels.'),
        # -- D456 depth --------------------------------------------------
        DeclareLaunchArgument(
            'depth_topics',
            default_value='/stonefish_ros2/GIRONA500/d456/depth/image_depth',
            description='Comma-separated depth image topics (16UC1/32FC1).'),
        DeclareLaunchArgument(
            'depth_base_sigma_m', default_value='0.01',
            description='Range-independent depth noise std dev [m].'),
        DeclareLaunchArgument(
            'depth_relative_sigma', default_value='0.01',
            description='Depth noise std dev as a fraction of range.'),
        DeclareLaunchArgument(
            'depth_dropout_probability', default_value='0.01',
            description='Per-pixel missed-return probability.'),
        DeclareLaunchArgument(
            'depth_range_dropout_probability', default_value='0.10',
            description='Extra dropout probability at depth_range_m.'),
        DeclareLaunchArgument(
            'depth_outlier_probability', default_value='0.005',
            description='Per-pixel multi-path outlier probability.'),
        DeclareLaunchArgument(
            'depth_outlier_scale', default_value='2.0',
            description='Outlier range multiplier span.'),
        DeclareLaunchArgument(
            'depth_range_m', default_value='6.0',
            description='Range used to scale range-dependent dropouts [m].'),
        # -- D456 IMU ----------------------------------------------------
        DeclareLaunchArgument(
            'imu_topics',
            default_value='/stonefish_ros2/GIRONA500/d456/imu',
            description='Comma-separated IMU topics to degrade.'),
        DeclareLaunchArgument(
            'imu_accel_sigma', default_value='0.02',
            description='Acceleration white-noise std dev [m/s^2].'),
        DeclareLaunchArgument(
            'imu_gyro_sigma', default_value='0.002',
            description='Angular-velocity white-noise std dev [rad/s].'),
        DeclareLaunchArgument(
            'imu_accel_bias_rw', default_value='0.001',
            description='Acceleration bias random-walk coefficient.'),
        DeclareLaunchArgument(
            'imu_gyro_bias_rw', default_value='0.0001',
            description='Gyro bias random-walk coefficient.'),
        DeclareLaunchArgument(
            'imu_vibration_accel', default_value='0.0',
            description='Thruster vibration amplitude [m/s^2] (0 disables).'),
        DeclareLaunchArgument(
            'imu_vibration_frequency_hz', default_value='40.0',
            description='Thruster vibration frequency [Hz].'),
        # -- Common ------------------------------------------------------
        DeclareLaunchArgument(
            'seed', default_value='0',
            description='RNG seed; 0 draws fresh entropy each run.'),
        DeclareLaunchArgument(
            'lazy_publish', default_value='true',
            description='Skip work for streams without subscribers.'),
        DeclareLaunchArgument(
            'threads', default_value='2',
            description='Executor threads per noise node.'),
    ]

    sonar_node = Node(
        package='sensor_noise_sim',
        executable='sonar_noise_node',
        name='sonar_noise_node',
        output='screen',
        parameters=[{
            'robot_name': arg('robot_name'),
            'stonefish_namespace': arg('stonefish_namespace'),
            'sonars': arg('sonars'),
            'input_topics': arg('sonar_input_topics'),
            'speckle_looks': arg('speckle_looks'),
            'speckle_amount': arg('speckle_amount'),
            'speckle_correlation_px': arg('speckle_correlation_px'),
            'rayleigh_sigma': arg('rayleigh_sigma'),
            'rayleigh_amount': arg('rayleigh_amount'),
            'publish_display': arg('publish_display'),
            'seed': arg('seed'),
            'lazy_publish': arg('lazy_publish'),
            'threads': arg('threads'),
        }],
    )

    image_node = Node(
        package='sensor_noise_sim',
        executable='image_noise_node',
        name='image_noise_node',
        output='screen',
        parameters=[{
            'input_topics': arg('image_topics'),
            'gaussian_sigma': arg('gaussian_sigma'),
            'signal_dependent_sigma': arg('signal_dependent_sigma'),
            'turbidity_blur_sigma': arg('turbidity_blur_sigma'),
            'marine_snow_count': arg('marine_snow_count'),
            'marine_snow_radius_px': arg('marine_snow_radius_px'),
            'marine_snow_brightness': arg('marine_snow_brightness'),
            'seed': arg('seed'),
            'lazy_publish': arg('lazy_publish'),
            'threads': arg('threads'),
        }],
    )

    depth_node = Node(
        package='sensor_noise_sim',
        executable='depth_noise_node',
        name='depth_noise_node',
        output='screen',
        parameters=[{
            'input_topics': arg('depth_topics'),
            'base_sigma_m': arg('depth_base_sigma_m'),
            'relative_sigma': arg('depth_relative_sigma'),
            'dropout_probability': arg('depth_dropout_probability'),
            'range_dropout_probability': arg(
                'depth_range_dropout_probability'),
            'outlier_probability': arg('depth_outlier_probability'),
            'outlier_scale': arg('depth_outlier_scale'),
            'range_m': arg('depth_range_m'),
            'seed': arg('seed'),
            'lazy_publish': arg('lazy_publish'),
            'threads': arg('threads'),
        }],
    )

    imu_node = Node(
        package='sensor_noise_sim',
        executable='imu_noise_node',
        name='imu_noise_node',
        output='screen',
        parameters=[{
            'input_topics': arg('imu_topics'),
            'accel_sigma': arg('imu_accel_sigma'),
            'gyro_sigma': arg('imu_gyro_sigma'),
            'accel_bias_rw': arg('imu_accel_bias_rw'),
            'gyro_bias_rw': arg('imu_gyro_bias_rw'),
            'vibration_accel': arg('imu_vibration_accel'),
            'vibration_frequency_hz': arg('imu_vibration_frequency_hz'),
            'seed': arg('seed'),
            'lazy_publish': arg('lazy_publish'),
            'threads': arg('threads'),
        }],
    )

    return LaunchDescription(
        arguments + [sonar_node, image_node, depth_node, imu_node])
