#!/usr/bin/env python3
"""
🤖 LAUNCH — Spawn robot + pont GZ uniquement
Usage :
  ros2 launch rl_navigation_ros2 spawn_robot.launch.py x:=0 y:=0
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, TimerAction
from launch.substitutions import LaunchConfiguration, Command, FindExecutable, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():

    x_arg = DeclareLaunchArgument('x', default_value='0.0')
    y_arg = DeclareLaunchArgument('y', default_value='0.0')
    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='true')

    urdf_file = PathJoinSubstitution(
        [FindPackageShare('rl_navigation_ros2'), 'urdf',
         'mobile_robot.urdf.xacro'])

    robot_description = Command([
        FindExecutable(name='xacro'), ' ', urdf_file
    ])

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': LaunchConfiguration('use_sim_time'),
        }],
        output='screen'
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-topic', 'robot_description',
            '-name',  'mobile_robot',
            '-x', LaunchConfiguration('x'),
            '-y', LaunchConfiguration('y'),
            '-z', '0.15',
        ],
        output='screen'
    )

    gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            '/tf_static@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
        ],
        output='screen'
    )

    return LaunchDescription([
        x_arg, y_arg, use_sim_time_arg,
        robot_state_publisher,
        TimerAction(period=1.0, actions=[spawn_robot]),
        TimerAction(period=2.0, actions=[gz_bridge]),
    ])
