"""One command for the live demo:

    ros2 launch vision_pose pose_demo.launch.py
    ros2 launch vision_pose pose_demo.launch.py rviz:=false
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

SHARE = get_package_share_directory('vision_pose')


def generate_launch_description():
    config = LaunchConfiguration('config_file')
    rviz = LaunchConfiguration('rviz')
    rviz_cfg = os.path.join(SHARE, 'rviz', 'pose_demo.rviz')
    rviz_args = ['-d', rviz_cfg] if os.path.exists(rviz_cfg) else []

    return LaunchDescription([
        DeclareLaunchArgument(
            'config_file',
            default_value=os.path.join(SHARE, 'config', 'objects.yaml')),
        DeclareLaunchArgument('rviz', default_value='true'),

        # camera_link (x forward, y left, z up) -> camera_optical_frame (z forward, x right, y down)
        Node(package='tf2_ros', executable='static_transform_publisher',
             arguments=['--frame-id', 'camera_link', '--child-frame-id', 'camera_optical_frame',
                        '--roll', '-1.5708', '--pitch', '0', '--yaw', '-1.5708']),

        Node(package='vision_pose', executable='object_pose_node', output='screen',
             parameters=[{'config_file': config}]),

        Node(package='rviz2', executable='rviz2', arguments=rviz_args,
             condition=IfCondition(rviz)),
    ])
