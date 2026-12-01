#!/bin/bash
# Typed command -> park in Gazebo with the single VL model; reports memory while everything runs.
cd "$(dirname "$0")/.."
OUT=results/chat_test; mkdir -p $OUT
source setup.sh >/dev/null 2>&1
bash scripts/gz_down.sh >/dev/null
ros2 launch signpark_gazebo sim.launch.py seed:=1 gui:=false rviz:=false > $OUT/sim.log 2>&1 &
sleep 30
ros2 launch signpark_navigation navigation.launch.py seed:=1 results_csv:=$OUT/trials.csv > $OUT/nav.log 2>&1 &
ros2 run signpark_perception lot_map --ros-args -p seed:=1 -p reveal_signs:=true > $OUT/lot.log 2>&1 &
sleep 20
free -h | head -2
python3 scripts/chat_smoke.py "which spots are free?" "parallel park please, closest to me" 2>&1 | grep -v "^terminate\|dumped"
free -h | head -2; ~/.local/ollama/bin/ollama ps | tail -1
bash scripts/gz_down.sh >/dev/null
