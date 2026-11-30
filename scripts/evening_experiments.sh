#!/bin/bash
# Run after RL training: 2D RL evaluation, Gazebo RL-vs-planner comparison, E2 and E3.
#   bash scripts/evening_experiments.sh <train_pid> <run_name>
# Everything is logged to results/evening/run.log; tables go to results/evening/*.txt.
# (no set -u: the ROS setup scripts use unset variables)
cd "$(dirname "$0")/.."
TRAIN_PID=${1:-}
RUN=${2:-her_v7}
OUT=results/evening
mkdir -p $OUT
LOG=$OUT/run.log
source setup.sh >/dev/null 2>&1
log() { echo "[$(date '+%F %T')] $*" | tee -a $LOG; }

# stop every Gazebo / ROS node of a session (bracketed patterns never match this script itself)
gz_down() {
  local pats='ros2 launch signpark_gazeb[o]|ros2 launch signpark_navigatio[n]|gz si[m]|parameter_bridg[e]|static_transform_publishe[r]|lib/signpark_perception/lot_ma[p]|lib/signpark_learning/rl_nod[e]|lib/signpark_navigation/park_serve[r]|planner_serve[r]|map_serve[r]|lifecycle_manage[r]|lib/signpark_navigation/scan_rout[e]'
  local pids; pids=$(pgrep -f "$pats"); [ -n "$pids" ] && kill -INT $pids 2>/dev/null; sleep 6
  pids=$(pgrep -f "$pats"); [ -n "$pids" ] && kill -9 $pids 2>/dev/null; sleep 2
}

# Gazebo + navigation (park_server logging to $2) + lot_map (true signs, lidar occupancy) for seed $1
gz_up() {
  local seed=$1 csv=$2
  ros2 launch signpark_gazebo sim.launch.py seed:=$seed gui:=false rviz:=false > $OUT/sim_$seed.log 2>&1 &
  sleep 30
  ros2 launch signpark_navigation navigation.launch.py seed:=$seed results_csv:=$csv > $OUT/nav_$seed.log 2>&1 &
  ros2 run signpark_perception lot_map --ros-args -p seed:=$seed -p reveal_signs:=true > $OUT/lot_$seed.log 2>&1 &
  sleep 20
  # drive the aisle once: the lidar sees every spot (occupancy), as in the real pipeline
  timeout 300 ros2 run signpark_navigation scan_route >> $LOG 2>&1
  grep occupancy $OUT/lot_$seed.log | tail -1 | tee -a $LOG
}

rl_up() {   # policy node with model $1 (seed $2)
  pkill -INT -f "lib/signpark_learning/rl_nod[e]"; sleep 3
  ros2 run signpark_learning rl_node --ros-args -p seed:=$2 -p model:=$1 > $OUT/rl_node.log 2>&1 &
  sleep 20
}

# ---------------------------------------------------------------- 0. wait for training
if [ -n "$TRAIN_PID" ]; then
  log "waiting for training (pid $TRAIN_PID) to finish"
  while kill -0 $TRAIN_PID 2>/dev/null; do sleep 30; done
  sleep 10
fi
log "training finished: $(tail -n 1 results/$RUN.log)"

# ---------------------------------------------------------------- 1. 2D evaluation
P=src/signpark_learning/policies/$RUN
for m in best final; do
  log "2D eval $m.zip level 3"
  OMP_NUM_THREADS=2 ros2 run signpark_learning evaluate $P/$m.zip --level 3 --episodes 25 \
    --plot $OUT/rl_eval_${m}_level3.png > $OUT/rl_eval_${m}_level3.txt 2>&1
  tail -n 6 $OUT/rl_eval_${m}_level3.txt | tee -a $LOG
done
MODEL=$(python3 - <<EOF
def score(f):
    for line in open(f):
        if line.startswith('all '):
            p = line.split()
            return float(p[2].rstrip('%')) - 0.5 * float(p[3].rstrip('%'))
    return -1e9
b, f = score('$OUT/rl_eval_best_level3.txt'), score('$OUT/rl_eval_final_level3.txt')
print('$P/best.zip' if b >= f else '$P/final.zip')
EOF
)
log "chosen model: $MODEL"
echo "$MODEL" > $OUT/chosen_model.txt
for lvl in 0 1 2; do
  log "2D eval chosen model level $lvl"
  OMP_NUM_THREADS=2 ros2 run signpark_learning evaluate $MODEL --level $lvl --episodes 25 \
    > $OUT/rl_eval_chosen_level$lvl.txt 2>&1
  tail -n 6 $OUT/rl_eval_chosen_level$lvl.txt | tee -a $LOG
done
cp $OUT/rl_eval_$(basename $MODEL .zip)_level3.txt $OUT/rl_eval_chosen_level3.txt

# ---------------------------------------------------------------- 2. RL vs planner in Gazebo (seed 1)
# Same aisle start for every method: 5 m before the spot entrance, inside the policy's training
# start window (env.AISLE_WINDOW).
CMP=results/rl_comparison.csv
SPAWNS="P04:7.1:-0.5:0.0 P05:9.8:-0.5:0.0 L01:-0.25:-0.5:0.0 A02:25.6:-0.5:0.0"
gz_down
gz_up 1 $CMP
rl_up $MODEL 1
for method in planner rl; do
  for sp in $SPAWNS; do
    IFS=: read sid x y yaw <<< "$sp"
    log "comparison: $method $sid from ($x, $y)"
    ros2 run signpark_navigation run_trials $sid --method $method --repeats 3 --spawn $x $y $yaw 2>&1 \
      | grep -E "^\[|trials succeeded|not available" | tee -a $LOG
  done
done
rl_up src/signpark_learning/policies/her_v3/final.zip 1
for sp in $SPAWNS; do
  IFS=: read sid x y yaw <<< "$sp"
  log "comparison: rl_handoff $sid from ($x, $y)"
  ros2 run signpark_navigation run_trials $sid --method rl_handoff --repeats 3 --spawn $x $y $yaw 2>&1 \
    | grep -E "^\[|trials succeeded|not available" | tee -a $LOG
done
ros2 run signpark_navigation trial_report --csv $CMP > $OUT/rl_comparison_report.txt 2>&1
cat $OUT/rl_comparison_report.txt >> $LOG
gz_down

# ---------------------------------------------------------------- 3. E2 / E3 (planner, lidar occupancy)
SINCE=$(date '+%Y-%m-%d %H:%M:%S')
echo "$SINCE" > $OUT/e2e3_since.txt
for seed in 1 2 3; do
  log "E2/E3 seed $seed"
  gz_up $seed results/park_trials.csv
  if [ $seed = 1 ]; then
    ros2 run signpark_navigation run_trials P04 P05 L01 A01 --repeats 3 2>&1 \
      | grep -E "^\[|trials succeeded|not available|unknown" | tee -a $LOG
  fi
  ros2 run signpark_navigation run_trials --all-free --include-no-parking --ignore-sign both 2>&1 \
    | grep -E "^\[|trials succeeded|not available|unknown" | tee -a $LOG
  gz_down
done
ros2 run signpark_navigation trial_report --since "$SINCE" > $OUT/e2e3_report.txt 2>&1
cat $OUT/e2e3_report.txt >> $LOG
log "ALL DONE"
