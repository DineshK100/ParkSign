#!/bin/bash
# Full demo test: starts everything (signs read by the VLM, no ground truth), then demo_e2e.py
# types the requests. Takes about an hour on a CPU.
#   bash scripts/demo_e2e.sh [seed]        -> results/demo_e2e/transcript.txt
cd "$(dirname "$0")/.."
SEED=${1:-1}
OUT=results/demo_e2e; mkdir -p $OUT
source setup.sh >/dev/null 2>&1
bash scripts/gz_down.sh >/dev/null
curl -s localhost:11434/api/version >/dev/null || { echo "start ollama serve first"; exit 1; }
rm -rf ~/.ros/signpark/scenario_$SEED/crops
ros2 launch signpark_gazebo sim.launch.py seed:=$SEED gui:=false rviz:=false > $OUT/sim.log 2>&1 &
sleep 30
ros2 launch signpark_navigation navigation.launch.py seed:=$SEED results_csv:=$OUT/trials.csv > $OUT/nav.log 2>&1 &
ros2 run signpark_perception lot_map --ros-args -p seed:=$SEED -p reveal_signs:=false > $OUT/lot.log 2>&1 &
ros2 run signpark_perception sign_reader --ros-args -p seed:=$SEED -p backend:=ollama > $OUT/sign_reader.log 2>&1 &
ros2 run signpark_learning rl_node --ros-args -p seed:=$SEED -p model:=src/signpark_learning/policies/her_v3/final.zip > $OUT/rl_node.log 2>&1 &
sleep 25
python3 scripts/demo_e2e.py --seed $SEED --out $OUT
# score the sign crops the camera saved during the scan
python -m signpark_perception.eval_signs --crops ~/.ros/signpark/scenario_$SEED/crops --backends ollama \
  --out $OUT/e1_sim_crops.csv > $OUT/e1_sim_crops.txt 2>&1
bash scripts/gz_down.sh >/dev/null
echo "DEMO E2E DONE"
