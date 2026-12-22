# Active Semantic Mapping with Mobile Manipulator in Horticultural Environments (ICRA 2025)
# Headless Docker replication of the simulation study with the free-moving camera (paper Fig. 6).
#
# Build:
#   docker build -t nbvplan:demo .
# Demo, CPU only, about 9 minutes: six plants, one start pose, 30 viewpoints per plant
# (it prints FAIL, see docker/REPLICATION_LOG.md):
#   docker run --rm nbvplan:demo
# Full protocol of the paper, about 80 minutes: ten start poses; keep the result files in ./results:
#   mkdir -p results && chmod a+w results
#   docker run --rm -e POSES=0,1,2,3,4,5,6,7,8,9 -e MAX_MINUTES=240 -e OUT_DIR=/results \
#     -v "$PWD/results:/results" nbvplan:demo
# Other settings (environment variables):
#   METHODS=OSAMCEP,RS,MI,UVC,UVPC,OAE,AE   information gain metrics
#   PLANTS=3,4,5,6,7,8                      plant models
#   NOISE=true                              segmentation noise (30 % wrong labels)
#   MAX_MINUTES=60                          stops the run after this time
FROM osrf/ros:noetic-desktop-full

# snapshots.ros.org, used by some versions of the base image, answers 403: use packages.ros.org.
RUN rm -f /etc/apt/sources.list.d/ros1-snapshots.list /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends curl ca-certificates git \
    && curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
       -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
       > /etc/apt/sources.list.d/ros1-latest.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-opencv python-is-python3 xvfb \
        ros-noetic-octomap ros-noetic-octomap-msgs ros-noetic-octomap-server \
        ros-noetic-compressed-image-transport \
    && rm -rf /var/lib/apt/lists/*

# scipy version from the README; numpy and scikit-learn from the same period (Python 3.8).
# SSMI-Mapping declares an INTERFACE library with source files, which needs CMake 3.19 or later;
# Ubuntu 20.04 has 3.16.
RUN pip3 install --no-cache-dir numpy==1.23.5 scipy==1.10.1 scikit-learn==1.3.2 cmake==3.22.6

# nanoflann 1.4.3 (README)
RUN git clone --depth 1 -b v1.4.3 https://github.com/jlblancoc/nanoflann.git /tmp/nanoflann \
    && cmake -S /tmp/nanoflann -B /tmp/nanoflann/build -DCMAKE_BUILD_TYPE=Release \
       -DNANOFLANN_BUILD_EXAMPLES=OFF -DNANOFLANN_BUILD_TESTS=OFF \
    && cmake --install /tmp/nanoflann/build && rm -rf /tmp/nanoflann

RUN useradd -m -u 1000 demo && mkdir -p /catkin_ws/src && chown -R demo:demo /catkin_ws
USER demo

# The mapping package: the authors' fork of SSMI, last commit of September 2024.
RUN git clone https://github.com/jrcuaranv/SSMI-agriculture.git /catkin_ws/src/SSMI-agriculture \
    && git -C /catkin_ws/src/SSMI-agriculture checkout -q bb9e00cc6a1b6436d3397931abd0048760725746

COPY --chown=demo:demo . /catkin_ws/src/nbv_planning
RUN cd /catkin_ws/src/nbv_planning/data/models && bash ./install_models.sh
RUN bash -c "source /opt/ros/noetic/setup.bash && cd /catkin_ws && catkin_make -j3 -DCMAKE_BUILD_TYPE=Release"

# Do not look for models online: all of them are in the repository.
ENV GAZEBO_MODEL_DATABASE_URI="" PYTHONUNBUFFERED=1 ROSCONSOLE_STDOUT_LINE_BUFFERED=1
WORKDIR /catkin_ws
CMD ["bash", "/catkin_ws/src/nbv_planning/docker/run_demo.sh"]
