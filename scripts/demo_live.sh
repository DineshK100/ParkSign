#!/bin/bash
# Live demo on the desktop (seed 1): Gazebo window, navigation, lot map (signs pre-loaded, occupancy
# from the lidar), the RL hand-off policy, and the chat window. Then record:
#   bash scripts/scan.sh          # clip 1: scan drive (lidar marks every spot)
#   bash scripts/reset_car.sh     # before each parking clip
#   type into the chat window     # clips 2-6
# Usage: bash scripts/demo_live.sh [rviz]      (rviz: also open RViz: spots, signs, planned path)
cd "$(dirname "$0")/.."
source setup.sh >/dev/null 2>&1
[ -n "$WAYLAND_DISPLAY$DISPLAY" ] || export DISPLAY=:0
export QT_QPA_PLATFORM=${QT_QPA_PLATFORM:-xcb}
RVIZ=false; [ "$1" = rviz ] && RVIZ=true
L=results/live; mkdir -p $L
bash scripts/gz_down.sh >/dev/null
curl -s localhost:11434/api/version >/dev/null || echo "WARNING: ollama serve is not running (typed requests need it)"
ros2 launch signpark_gazebo sim.launch.py seed:=1 gui:=true rviz:=$RVIZ > $L/sim.log 2>&1 &
sleep 40
ros2 launch signpark_navigation navigation.launch.py seed:=1 results_csv:=$L/trials.csv > $L/nav.log 2>&1 &
ros2 run signpark_perception lot_map --ros-args -p seed:=1 -p reveal_signs:=true > $L/lot.log 2>&1 &
ros2 run signpark_learning rl_node --ros-args -p seed:=1 -p model:=src/signpark_learning/policies/her_v3/final.zip > $L/rl_node.log 2>&1 &
sleep 20
ros2 run signpark_interaction chat > $L/chat.log 2>&1 &
echo "ready: run 'bash scripts/scan.sh' for the scanning clip, then type requests in the chat window."
echo "stop everything with: bash scripts/gz_down.sh"
wait
