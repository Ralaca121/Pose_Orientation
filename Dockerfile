ARG ROS_DISTRO=jazzy
FROM ros:${ROS_DISTRO}

ARG ROS_DISTRO
RUN apt-get update && apt-get install -y \
    ros-${ROS_DISTRO}-tf2-ros \
    ros-${ROS_DISTRO}-rviz2 \
    python3-numpy \
    python3-opencv \
    python3-yaml \
    python3-colcon-common-extensions \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
CMD ["bash"]