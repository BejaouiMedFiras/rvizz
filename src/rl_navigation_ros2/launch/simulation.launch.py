#!/usr/bin/env python3
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription,
    TimerAction, LogInfo, SetEnvironmentVariable,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command, FindExecutable
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    pkg    = get_package_share_directory('rl_navigation_ros2')
    gz_pkg = get_package_share_directory('ros_gz_sim')

    headless_arg = DeclareLaunchArgument('headless', default_value='false')
    rviz_arg     = DeclareLaunchArgument('rviz',     default_value='true')
    rl_node_arg  = DeclareLaunchArgument('rl_node',  default_value='true')

    headless    = LaunchConfiguration('headless')
    launch_rviz = LaunchConfiguration('rviz')
    launch_rl   = LaunchConfiguration('rl_node')

    world_file   = os.path.join(pkg, 'worlds', 'navigation_world.sdf')
    urdf_file    = os.path.join(pkg, 'urdf',   'mobile_robot.urdf.xacro')
    rviz_config  = os.path.join(pkg, 'config', 'rviz', 'navigation.rviz')
    params_file  = os.path.join(pkg, 'config', 'rl_params.yaml')
    bridge_yaml  = os.path.join(pkg, 'config', 'gz_bridge.yaml')

    robot_description = ParameterValue(
        Command([FindExecutable(name='xacro'), ' ', urdf_file]),
        value_type=str)

    # ── Gazebo ───────────────────────────────────────────────────────────────
    gz_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gz_pkg, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': f'-r {world_file}',
                          'on_exit_shutdown': 'true'}.items(),
        condition=UnlessCondition(headless))

    gz_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gz_pkg, 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': f'-r -s {world_file}',
                          'on_exit_shutdown': 'true'}.items(),
        condition=IfCondition(headless))

    # ── robot_state_publisher ─────────────────────────────────────────────────
    rsp = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{'robot_description': robot_description,
                     'use_sim_time': True}],
        output='screen')

    # ── Spawn ────────────────────────────────────────────────────────────────
    spawn = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description',
                   '-name', 'mobile_robot',
                   '-x', '0.0', '-y', '0.0', '-z', '0.15'],
        output='screen')

    # ── Pont GZ→ROS via yaml ─────────────────────────────────────────────────
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_ros_bridge',
        parameters=[{
            'use_sim_time': True,
            'config_file': bridge_yaml,
        }],
        output='screen')

    # ── Joint states (roues) ──────────────────────────────────────────────────
    joint_state_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='joint_state_bridge',
        parameters=[{'use_sim_time': True}],
        arguments=[
            '/world/navigation_world/model/mobile_robot/joint_state'
            '@sensor_msgs/msg/JointState[gz.msgs.Model',
        ],
        remappings=[
            ('/world/navigation_world/model/mobile_robot/joint_state',
             '/joint_states'),
        ],
        output='screen')

    # ── Nœud RL ──────────────────────────────────────────────────────────────
    rl_node = TimerAction(period=6.0, actions=[
        Node(package='rl_navigation_ros2',
             executable='robot_node',
             name='rl_navigation_node',
             parameters=[params_file, {'use_sim_time': True}],
             output='screen',
             condition=IfCondition(launch_rl))])

    # ── RViz2 (use_sim_time=False pour éviter les jumps) ─────────────────────
    rviz = TimerAction(period=5.0, actions=[
        Node(package='rviz2',
             executable='rviz2',
             arguments=['-d', rviz_config],
             parameters=[{'use_sim_time': False}],
             output='screen',
             condition=IfCondition(launch_rviz))])

    return LaunchDescription([
        SetEnvironmentVariable('QT_X11_NO_MITSHM', '1'),
        headless_arg, rviz_arg, rl_node_arg,
        LogInfo(msg='=== RL Navigation ROS2 — Démarrage ==='),
        gz_gui, gz_headless,
        rsp,
        TimerAction(period=2.0, actions=[spawn]),
        TimerAction(period=3.5, actions=[bridge, joint_state_bridge]),
        rl_node,
        rviz,
    ])
