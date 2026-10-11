ARG BASE_IMAGE=arena:dev
FROM ${BASE_IMAGE}
USER root
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-rclpy ros-jazzy-nav2-msgs ros-jazzy-tf2-ros \
    ros-jazzy-cv-bridge ros-jazzy-lifecycle-msgs \
    python3-pil python3-numpy python3-requests python3-aiohttp python3-pytest python3-pytest-asyncio \
    && rm -rf /var/lib/apt/lists/*
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 ROS_LOG_DIR=/outputs/ros \
    PYTHONPATH=/workspace/InternNav
WORKDIR /workspace/InternNav
HEALTHCHECK NONE
# Python 3.12 runs only the lightweight client. The inference package keeps its
# separate Torch environment and existing model dependency volume. Arena installation is needed only by RPP tests.
ENTRYPOINT ["/bin/bash", "--noprofile", "--norc", "-c", "set -e; source /opt/ros/jazzy/setup.bash; if [[ ${INTERNNAV_RUN_RPP_TESTS:-0} == 1 ]]; then source /opt/arena_ws/install/setup.bash; fi; exec /usr/bin/python3 \"$@\"", "internnav-arena"]
CMD ["-m", "integrations.arena.client", "--trace-dir", "/outputs"]
