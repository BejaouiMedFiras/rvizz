#!/usr/bin/env python3
"""
🤖 LAUNCH — Nœud RL uniquement
Utile quand Gazebo est déjà lancé ou pour un vrai robot.
Usage :
  ros2 launch rl_navigation_ros2 rl_only.launch.py
  ros2 launch rl_navigation_ros2 rl_only.launch.py use_sim_time:=false
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='true')

    params_file = PathJoinSubstitution(
        [FindPackageShare('rl_navigation_ros2'), 'config', 'rl_params.yaml'])

    rl_node = Node(
        package='rl_navigation_ros2',
        executable='robot_node',
        name='rl_navigation_node',
        parameters=[
            params_file,
            {'use_sim_time': LaunchConfiguration('use_sim_time')}
        ],
        output='screen',
        emulate_tty=True,
    )

    return LaunchDescription([use_sim_time_arg, rl_node])
