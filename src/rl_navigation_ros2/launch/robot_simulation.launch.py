import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction, LogInfo
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():

    pkg            = get_package_share_directory('rl_navigation_ros2')
    ros_gz_sim_pkg = get_package_share_directory('ros_gz_sim')

    xacro_file  = os.path.join(pkg, 'urdf',   'mobile_robot.urdf.xacro')
    world_file  = os.path.join(pkg, 'worlds', 'navigation_world.sdf')
    bridge_yaml = os.path.join(pkg, 'config', 'gz_bridge.yaml')
    rviz_config = os.path.join(pkg, 'config', 'robot.rviz')

    # ── Launch arguments ─────────────────────────────────────────────────────
    open_rviz_arg = DeclareLaunchArgument('open_rviz',  default_value='true')
    x_arg         = DeclareLaunchArgument('x_spawn',    default_value='0.0')
    y_arg         = DeclareLaunchArgument('y_spawn',    default_value='0.0')
    z_arg         = DeclareLaunchArgument('z_spawn',    default_value='0.15')

    # ── Robot description (xacro → URDF string) ──────────────────────────────
    robot_description = ParameterValue(
        Command(['xacro ', xacro_file]),
        value_type=str
    )

    # ── ① robot_state_publisher ───────────────────────────────────────────────
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
        }]
    )

    # ── ② Gazebo Harmonic ─────────────────────────────────────────────────────
    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(ros_gz_sim_pkg, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': f'-r {world_file}',
            'on_exit_shutdown': 'true',
        }.items()
    )

    # ── ③ ROS ↔ Gazebo bridge ─────────────────────────────────────────────────
    gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='gz_bridge',
        output='screen',
        parameters=[{
            'config_file': bridge_yaml,
            'use_sim_time': True,
        }]
    )

    # ── ④ Spawn robot (delayed 4 s to ensure Gazebo is ready) ────────────────
    spawn_robot = TimerAction(
        period=4.0,
        actions=[
            LogInfo(msg='>>> Spawning mobile_robot into Gazebo...'),
            Node(
                package='ros_gz_sim',
                executable='create',
                name='spawn_robot',
                output='screen',
                arguments=[
                    '-name',  'mobile_robot',
                    '-topic', '/robot_description',
                    '-x', LaunchConfiguration('x_spawn'),
                    '-y', LaunchConfiguration('y_spawn'),
                    '-z', LaunchConfiguration('z_spawn'),
                ]
            )
        ]
    )

    # ── ⑤ joint_state_publisher (publishes /joint_states for wheel joints) ───
    joint_state_publisher = Node(
        package='joint_state_publisher',
        executable='joint_state_publisher',
        name='joint_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    # ── ⑥ RL robot node ───────────────────────────────────────────────────────
    robot_node = Node(
        package='rl_navigation_ros2',
        executable='robot_node',
        name='rl_navigation_node',
        output='screen',
        parameters=[{
            'wheel_radius':    0.1,
            'wheel_base':      0.5,
            'max_linear_vel':  0.9,
            'max_angular_vel': 1.2,
            'lidar_max_range': 10.0,
            'use_sim_time':    True,
        }]
    )

    # ── ⑦ RViz2 ──────────────────────────────────────────────────────────────
    rviz2 = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        condition=IfCondition(LaunchConfiguration('open_rviz'))
    )

    return LaunchDescription([
        open_rviz_arg, x_arg, y_arg, z_arg,
        robot_state_publisher,   # ① first — provides /robot_description
        gz_sim,                  # ② Gazebo
        gz_bridge,               # ③ bridge
        joint_state_publisher,   # ⑤ wheel joint states
        spawn_robot,             # ④ spawn after 4 s delay
        robot_node,              # ⑥ RL agent
        rviz2,                   # ⑦ visualisation
    ])