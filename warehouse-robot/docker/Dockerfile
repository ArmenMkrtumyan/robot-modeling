# ROS 2 Jazzy for the MasterPi's Jetson Nano (linux/arm64).
FROM ros:jazzy-ros-base

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ros-jazzy-cv-bridge \
      ros-jazzy-control-msgs \
      python3-opencv \
      python3-numpy \
      python3-yaml \
      python3-serial \
      v4l-utils \
 && rm -rf /var/lib/apt/lists/*

# Keep ROS traffic on the Jetson itself: no discovery over Wi-Fi.
ENV ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST

COPY entrypoint.sh /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
