# SignPark

A car-like robot in ROS 2 + Gazebo that reads parking signs with a local vision-language model,
finds free spots with its lidar, takes a typed request ("back in somewhere near the entrance") and
parks the way the sign says: head-in, back-in, parallel or angled, or not at all if it says no
parking. Parking is done either by a Hybrid-A* planner or by a learned RL policy. CSC 591 final project.

```
cameras -> sign reader (qwen2.5vl:3b) ─┐
lidar   -> occupancy ──────────────────┴─> lot map ─┐
typed request -> same model -> chooser ─────────────┴─> spot + sign -> planner / RL policy
```

| Package | What's in it |
|---|---|
| `signpark_msgs` | Messages and the `Park` action |
| `signpark_description` | The car (`config/car.yaml`) |
| `signpark_gazebo` | Lot generator, Gazebo world, sign photos (`signs/`) |
| `signpark_perception` | Sign reader, lidar occupancy, lot map, sign evaluation (E1) |
| `signpark_navigation` | Hybrid-A* planning, path tracking, the park server, batch trials (E2/E3) |
| `signpark_learning` | RL policy (SAC + HER): 2D training env, training, evaluation, `rl_node` |
| `signpark_interaction` | Typed requests: chat window and evaluation (E4) |

The write-up is in `docs/paper/main.tex`; the RL part in more depth in `docs/report_rl.md`.

## Setup

Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

```bash
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-nav2-bringup \
                 ros-jazzy-nav2-smac-planner python3.12-venv python3-colcon-common-extensions
sudo apt install tesseract-ocr        # optional, only for the OCR comparison in E1

cd ParkSign
python3 -m venv --system-site-packages .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu    # first, or you get the huge CUDA build
pip install -r requirements.txt

curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen2.5vl:3b              # the only model needed (signs and typed requests)

source /opt/ros/jazzy/setup.bash
python -m colcon build --symlink-install
```

No sudo for Ollama? Download `ollama-linux-arm64.tar.zst` (or `-amd64`) from the Ollama GitHub
releases, unpack it into `~/.local/ollama`, add `~/.local/ollama/bin` to your PATH and start
`ollama serve &` after each reboot.

In every new terminal, from the repo root:

```bash
source setup.sh
```

## Demo

```bash
bash scripts/demo_live.sh &           # Gazebo, navigation, lot map, RL node and the chat window
bash scripts/scan.sh                  # drive down the aisle so the lidar sees every spot
bash scripts/reset_car.sh             # back to the entrance, before each parking request
```

Then type into the chat window, for example (seed 1):

| Type | What happens |
|---|---|
| `I want to back in, closest to the entrance` | P02, planner |
| `parallel park please` | L01, planner |
| `Park near the closest head in parking using RL handoff` | P04, planner then RL policy |
| `an angled spot please, hand-off` | A01, planner then RL policy |
| `park in A03` | refused, the sign says no parking |

`bash scripts/gz_down.sh` stops everything. Here the signs are pre-loaded so you don't wait for the
sign reader; occupancy still comes from the lidar.

Notes:
- With less than ~12 GB of RAM and no GPU, run `ollama stop qwen2.5vl:3b` after the sign reader has
  finished, or Gazebo starts swapping. On a CPU-only machine each request takes a minute or two.
- Avoid head-in at P06 on seed 1; the tracker fails there (see the paper).

## Running things by hand

```bash
ros2 launch signpark_gazebo sim.launch.py seed:=1 gui:=true rviz:=true
ros2 launch signpark_navigation navigation.launch.py seed:=1           # wait for "park server ready"
ros2 run signpark_perception lot_map --ros-args -p seed:=1 -p reveal_signs:=true
ros2 run signpark_navigation scan_route                                  # lidar occupancy

ros2 run signpark_navigation park P04                       # planner
ros2 run signpark_navigation park P05 --ignore-sign         # sign-blind baseline
ros2 run signpark_interaction chat                          # typed requests
```

To have the model read the signs instead, start the lot map with `reveal_signs:=false` and run
`ros2 run signpark_perception sign_reader --ros-args -p seed:=1` before the scan. It takes about
1-2 minutes per sign on a CPU and a few seconds on a GPU.

For the RL methods, also start the policy node, then use `--method rl` or `--method rl_handoff`
(or say "using the hand-off" in the chat):

```bash
ros2 run signpark_learning rl_node --ros-args -p seed:=1 -p model:=src/signpark_learning/policies/her_v3/final.zip
```

`her_v3` is the policy used for the hand-off; `her_v7` is the final standalone policy.

## Experiments

| | Command | Result |
|---|---|---|
| E1 sign reading (24 real photos) | `bash scripts/run_e1_real.sh` | VLM 23/24, OCR 9/24; 15/18 signs in the lot |
| E2/E3 parking, sign-aware vs. blind | `bash scripts/evening_experiments.sh` | 36/37 parked, median 0.04 m; correct 97.5% vs. 45% |
| RL policy | `ros2 run signpark_learning train ...` then `evaluate` | 85% near the spot, 8% from the aisle; hand-off 11/12 |
| E4 typed requests | `ros2 run signpark_interaction eval_commands` | right spot 98% / 100% (dev / held-out) |
| Full system run | `bash scripts/demo_e2e.sh` | 7 of 8 typed requests parked |

Results are written to `results/`. Details and discussion are in the paper. The sign photos and
their licences are listed in `src/signpark_gazebo/signs/ATTRIBUTION.md`.

## Useful commands

```bash
python -m pytest src/signpark_learning/test src/signpark_interaction/test -q    # tests
ros2 run signpark_gazebo make_scenario --seed 3          # generate a scenario without launching
ros2 run signpark_navigation trial_report                # summarise results/park_trials.csv
ollama ps                                                # which models are loaded
```

If the park server isn't found, navigation isn't running yet. If nodes can't see each other, check
that every terminal has the same `ROS_DOMAIN_ID`.
