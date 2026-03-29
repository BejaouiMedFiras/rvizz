from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'rl_navigation_ros2'

setup(
    name=package_name,
    version='2.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config', 'rviz'),
            glob('config/rviz/*.rviz')),
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml')),
        (os.path.join('share', package_name, 'urdf'),
            glob('urdf/*.xacro') + glob('urdf/*.urdf')),
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*.sdf')),
        (os.path.join('share', package_name, 'models', 'mobile_robot'),
            glob('models/mobile_robot/*')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='bejaoui',
    maintainer_email='bejaoui@example.com',
    description='Deep RL Navigation — ROS2 + Gazebo + RViz',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'robot_node      = rl_navigation_ros2.robot_node:main',
            'map_visualizer  = rl_navigation_ros2.map_visualizer:main',
        ],
    },
)
