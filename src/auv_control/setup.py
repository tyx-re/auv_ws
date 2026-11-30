import os
from glob import glob

from setuptools import setup

package_name = 'auv_control'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
         glob(os.path.join('launch', '*.launch.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='Thruster motion control for the hybrid AUV, following the '
                'AUV-v5 board low-level firmware.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'thruster_controller = auv_control.thruster_controller:main',
            'thruster_speed_loop = auv_control.thruster_speed_loop:main',
            'velocity_loop = auv_control.velocity_loop:main',
            'station_keeping = auv_control.station_keeping:main',
            'keyboard_teleop = auv_control.keyboard_teleop:main',
            'policy_command_guard = auv_control.policy_command_guard:main',
        ],
    },
)
