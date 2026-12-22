#!/usr/bin/env bash
# Runs the simulation study headless and compares it with Fig. 6 of the paper.
set -eo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/noetic/setup.bash
source /catkin_ws/devel/setup.bash

out="${OUT_DIR:-$(mktemp -d)}"
noise="${NOISE:-false}"
echo "[demo] plants ${PLANTS:=3,4,5,6,7,8}, metrics ${METHODS:=OSAMCEP}, start poses ${POSES:=0}, noise $noise, output $out"

# The camera of Gazebo needs an X display; Xvfb with Mesa software rendering is enough.
status=0
timeout --signal=INT --kill-after=60 "${MAX_MINUTES:-60}m" \
  xvfb-run -a -s "-screen 0 1280x1024x24" \
  roslaunch "$here/demo.launch" out_dir:="$out" plants:="$PLANTS" methods:="$METHODS" \
    poses:="$POSES" noise:="$noise" > "$out/run.log" 2>&1 || status=$?
grep -a "Traceback\|Error" "$out/run.log" | sort | uniq -c | head -20 || true
echo "[demo] roslaunch exit status $status"

python3 "$here/check_results.py" "$out" --plants "$PLANTS" --methods "$METHODS" --poses "$POSES" --noise "$noise"
