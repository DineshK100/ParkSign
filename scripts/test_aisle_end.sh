#!/bin/bash
# Reproduce / verify parking right after the scan drive (car at the far end of the aisle).
#   bash scripts/test_aisle_end.sh [seed] [spots...]
cd "$(dirname "$0")/.."
SEED=${1:-1}; shift; SPOTS=${@:-P02 L01 A02}
OUT=results/aisle_end; mkdir -p $OUT
source setup.sh >/dev/null 2>&1
bash scripts/gz_down.sh >/dev/null
ros2 launch signpark_gazebo sim.launch.py seed:=$SEED gui:=false rviz:=false > $OUT/sim.log 2>&1 &
sleep 30
ros2 launch signpark_navigation navigation.launch.py seed:=$SEED results_csv:=$OUT/trials.csv > $OUT/nav.log 2>&1 &
ros2 run signpark_perception lot_map --ros-args -p seed:=$SEED -p reveal_signs:=true > $OUT/lot.log 2>&1 &
sleep 20
for sp in $SPOTS; do
  # drive the aisle first, as in the real pipeline: the car ends at the far end
  gz service -s /world/signpark_lot/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 3000 \
    --req 'name: "signpark_car", position: {x: -6, y: -1.5, z: 0.05}, orientation: {w: 1}' > /dev/null
  sleep 3
  timeout 300 ros2 run signpark_navigation scan_route > /dev/null 2>&1
  echo "== $sp from the end of the aisle"
  timeout 400 ros2 run signpark_navigation park $sp 2>&1 | tail -1
done
grep -iE "fail|abort|occupied|timeout|exceed|no valid|start" $OUT/nav.log | grep -v "^\[INFO\].*lifecycle" | tail -15
bash scripts/gz_down.sh >/dev/null
