import os
from glob import glob

from setuptools import setup

package_name = 'sensor_noise_sim'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
         ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
         glob(os.path.join('launch', '*.launch.py'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='root',
    maintainer_email='root@todo.todo',
    description='Simulated sonar speckle/Rayleigh and optical Gaussian noise.',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'sonar_noise_node = sensor_noise_sim.sonar_noise_node:main',
            'image_noise_node = sensor_noise_sim.image_noise_node:main',
            'depth_noise_node = sensor_noise_sim.depth_noise_node:main',
            'imu_noise_node = sensor_noise_sim.imu_noise_node:main',
        ],
    },
)
