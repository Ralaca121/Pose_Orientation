from glob import glob
from setuptools import find_packages, setup

package_name = 'vision_pose'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config',
         glob('config/*.yaml') + glob('config/*.npz')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='virtuoso',
    maintainer_email='odunayoojomo0@gmail.com',
    description='PDE3802 Assessment 2: object detection and 3D pose estimation published as TF frames',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'video_cam = vision_pose.video_cam:main',
            'aruco_pose = vision_pose.aruco_pose:main',
            'object_pose_node = vision_pose.object_pose_node:main',
            'camera_publisher_node = vision_pose.camera_publisher_node:main',
            'pose_estimator_node = vision_pose.pose_estimator_node:main',
            'circle_tf_node = vision_pose.circle_tf_node:main',
        ],
    },
)
