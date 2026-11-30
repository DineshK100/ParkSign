# SignPark

A car-like (Ackermann) robot in ROS 2 + Gazebo that reads real parking-sign photos with a
vision-language model and parks the way each sign requires (head-in, back-in, parallel, angled,
or no parking).

CSC 591 final project.

| Package | What it does |
|---|---|
| `signpark_msgs` | Messages (`SpotInfo`, `LotState`, `SignReading`) and the `Park` action |
| `signpark_description` | Car model: dimensions, Ackermann steering, cameras, lidar (`config/car.yaml`) |
| `signpark_gazebo` | Parking-lot generator (random occupancy and signs per seed), Gazebo world, bridge, RViz |
| `signpark_perception` | Sign reader (Ollama VLM / Claude / OCR), lot map, sign-accuracy evaluation (E1) |
| `signpark_navigation` | Hybrid-A* planner (Nav2 Smac) + path tracker, `park` action server, scan route, batch trials + report (E2/E3) |
| `signpark_learning` | RL policy (SAC+HER): 2D training environment, Reeds-Shepp reward, training, evaluation, `rl_node` for Gazebo |
| `signpark_interaction` | Voice/LLM spot selection, not written yet |

---

## 1. One-time setup

Tested on Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

### System packages

```bash
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-nav2-bringup \
                 ros-jazzy-nav2-smac-planner python3.12-venv python3-colcon-common-extensions
sudo apt install tesseract-ocr   # only needed for the OCR baseline
```

### Python venv

```bash
cd ParkSign                                  # the repo root, wherever you cloned it
deactivate 2>/dev/null                       # leave any other venv (e.g. pytorch) first
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # FIRST: else stable-baselines3 pulls the multi-GB CUDA build
pip install -r requirements.txt
```

### Local vision model (Ollama)

```bash
curl -fsSL https://ollama.com/install.sh | sh   # if Ollama is not installed
ollama pull qwen2.5vl:3b
```

### Build

```bash
source /opt/ros/jazzy/setup.bash
python -m colcon build --symlink-install
```

Use `python -m colcon` with the venv active, so the installed nodes run with the venv's Python.
Rebuild after adding or renaming files; with `--symlink-install`, edits to existing Python files
work without a rebuild.

---

## 2. Every new terminal

Run this in **every** terminal before any other command (from the repo root):

```bash
source setup.sh     # venv + ROS 2 Jazzy + this workspace
```

---

## 3. Demo: park in a spot

Use the same `seed` in every terminal. The seed picks which spots are occupied and which sign
each post carries.

**Terminal 1: simulator** (Gazebo + RViz)

```bash
ros2 launch signpark_gazebo sim.launch.py seed:=1 gui:=true rviz:=true
```

`gui:=false` runs Gazebo headless (saves GPU); RViz still shows everything.

**Terminal 2: planner + park server.** Wait until it prints `park server ready`.

```bash
ros2 launch signpark_navigation navigation.launch.py seed:=1
```

**Terminal 3: lot map** (spot list + colored spots in RViz)

```bash
ros2 run signpark_perception lot_map --ros-args -p seed:=1 -p reveal_signs:=true
```

`reveal_signs:=true` gives the lot map the true sign classes without reading them.
For the sign reader instead, see section 4.

**Terminal 4: park**

```bash
ros2 run signpark_navigation park P05             # back-in (seed 1)
ros2 run signpark_navigation park P04             # head-in
ros2 run signpark_navigation park L01             # parallel
ros2 run signpark_navigation park P05 --ignore-sign   # sign-blind baseline (E3)
```

Each run prints the result and appends a row to `results/park_trials.csv`.

The car does **not** reset between runs. Before the next `park`, put it back at the start:

```bash
gz service -s /world/signpark_lot/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean \
  --timeout 3000 --req 'name: "signpark_car", position: {x: -6, y: -1.5, z: 0.05}, orientation: {w: 1}'
```

For many trials in a row, use `run_trials` (section 6): it resets the car before every trial.

Spot IDs: `P01`–`P10` perpendicular, `L01`–`L03` parallel, `A01`–`A05` angled.
With seed 1, these are refused (occupied or "no parking"): P01, P03, P07, P08, P09, L02, A03, A04, A05.

To force a sign onto a spot: `sim.launch.py seed:=1 force:="P03=back_in"`.
Use the same `force` value when you regenerate the scenario.

---

## 4. Reading the signs with the local VLM

Same as section 3, but terminal 3 runs the lot map **without** the true signs, and the sign
reader plus a drive past the signs are added:

```bash
# Terminal 3
ros2 run signpark_perception lot_map --ros-args -p seed:=1 -p reveal_signs:=false

# Terminal 5: sign reader (Ollama qwen2.5vl:3b by default)
ros2 run signpark_perception sign_reader --ros-args -p seed:=1 -p backend:=ollama

# Terminal 6: drive down the lane past every sign
ros2 run signpark_navigation scan_route
```

Watch the readings:

```bash
ros2 topic echo /signpark/sign_readings
```

Other backends: `-p backend:=claude` (needs `ANTHROPIC_API_KEY`), `-p backend:=ocr`
(needs `tesseract-ocr`), `-p backend:=ground_truth`. Change the Ollama model with
`-p model:=<name>`.

Sign crops are saved to `~/.ros/signpark/scenario_<seed>/crops/`.

When `scan_route` prints `scan done` and every sign is logged, park as in section 3. The park
server now uses the signs the VLM read (a spot whose sign was not read yet is refused).
Seed 1 result: 18/18 signs read correctly, ~2 s per sign while Gazebo is rendering (0.5 s offline).

Score the crops afterwards (E1 on sim images):

```bash
python -m signpark_perception.eval_signs --crops ~/.ros/signpark/scenario_1/crops --backends ollama \
  --out results/e1_sim_crops_seed1.csv
```

---

## 5. Experiment E1: sign accuracy on photos

Put sign photos in `src/signpark_gazebo/signs/<class>/` with these class folders:
`head_in`, `back_in`, `parallel`, `angled`, `no_parking`.

```bash
ollama serve &      # if Ollama is not already running
python -m signpark_perception.eval_signs --dir src/signpark_gazebo/signs --backends ollama
python -m signpark_perception.eval_signs --dir src/signpark_gazebo/signs --backends ollama ocr
python -m signpark_perception.eval_signs --crops ~/.ros/signpark/scenario_1/crops --backends ollama
```

Add `--include-synthetic` to also score the generated `synthetic_*` placeholder signs.
Results go to `results/e1_signs.csv`, and accuracy plus a confusion matrix are printed.

---

## 6. Experiments E2 / E3: batch parking trials

Terminals 1-3 as in section 3 (or section 4 to use VLM-read signs). Then:

```bash
# E2: parking accuracy, a few spots, repeated
ros2 run signpark_navigation run_trials P04 P05 L01 A01 --repeats 3

# E3: every free spot (including "no parking" ones), sign-aware and sign-blind
ros2 run signpark_navigation run_trials --all-free --include-no-parking --ignore-sign both

# Tables per sign class and sign-aware vs. sign-blind
ros2 run signpark_navigation trial_report
ros2 run signpark_navigation trial_report --since "2026-11-27"
```

`run_trials` stops the car, teleports it to the spawn and waits until odometry shows it at rest
before every trial, so trials never overlap. Refusing a "no parking" spot is logged as a trial
(`refused: no parking`); `trial_report` counts it as correct behaviour.

---

## 7. RL parking policy (method B)

The policy is trained in a fast 2D environment (`signpark_learning`, ~1000 env steps/s) built from
the same car (`car.yaml`), lot geometry (`world_gen.obstacles()`), collision check and goal poses
(`maneuver.park_goal()`) as the Gazebo world, then deployed in Gazebo by `rl_node`.

- **Observation** (target spot's frame): speed, steering angle, 36 lidar sectors, car pose and goal
  pose (x, y, cos, sin). The sign only changes the goal pose, so one policy covers all four maneuvers.
- **Lidar**: the sim casts Gazebo's exact 360-beam pattern and reduces it with the same
  `scan_to_sectors()` the ROS node will use. The 0.15 m curb is invisible to the lidar (it is mounted
  at 1.35 m) but counts for collisions. `check_lidar` compares with the real `/scan`.
- **Action**: acceleration and steering angle. **Reward** (`--reward rs`, default): -0.1 × the
  Reeds-Shepp distance to the goal's tolerance box (shortest forward/reverse path at the car's
  turning radius, `reeds_shepp.py`), collision penalty (the car is stopped and put back), small
  gear-change penalty, bonus for parking within 0.20 m / 4° and stopped. `--reward highway` is
  highway-env's -(weighted Euclidean pose distance)^0.5, used for her_v1-v3: since a car cannot move
  sideways, it made stopping next to the goal the optimal policy for back-in, parallel and near
  misses (see the env.py docstring).
- **Algorithm**: SAC + HER (Stable-Baselines3) with a curriculum: start next to the goal (levels 0-2),
  then in the aisle near the spot (level 3, where the planner will hand over).
- **Randomization**: neighbor occupancy and car positions, steering gain and rate, acceleration,
  action delay, lidar noise/dropout, odometry noise.

```bash
python -m pytest src/signpark_learning/test -q               # environment checks (28 tests)

ros2 run signpark_learning train --name her_v1 --steps 2000000   # SAC+HER, auto curriculum
ros2 run signpark_learning train --name sac_check --algo sac --steps 200000 --max-level 0   # sanity check
tensorboard --logdir src/signpark_learning/policies/tb

ros2 run signpark_learning evaluate src/signpark_learning/policies/her_v1/best.zip --plot results/rl_eval.png
ros2 run signpark_learning evaluate --random --episodes 3 --plot /tmp/random.png       # env check

# 2D lidar vs. Gazebo /scan (start sim.launch.py seed:=1 first)
ros2 run signpark_learning check_lidar --seed 1
```

Runs are saved to `src/signpark_learning/policies/<name>/` (`best.zip`, `final.zip`, checkpoints,
`args.json`, `best.json`). Training speed on the 5-core VM: ~70-100 env steps/s (gradient updates
dominate), i.e. 3-4 h per million steps.

**On a GPU (Google Colab)**: `colab/train_colab.ipynb` clones the repo, installs the pip packages
(no ROS needed), trains with checkpoints, replay buffer and curriculum state on Google Drive, and
continues after a disconnect (`--resume auto`). About 3-5x faster than the VM.

**In Gazebo** (sim + navigation + `lot_map` running as in section 3):

```bash
ros2 run signpark_learning rl_node --ros-args -p seed:=1 -p model:=src/signpark_learning/policies/her_v6/best.zip
ros2 run signpark_navigation park P04 --method rl           # standalone policy (method B)
ros2 run signpark_navigation park P04 --method rl_handoff   # planner drives close, policy parks
ros2 run signpark_navigation run_trials P04 P05 L01 A02 --method rl_handoff --repeats 3
```

`rl_handoff` is a stop-gap while the standalone policy cannot yet park from aisle starts: the planner
drives to 4 m in front of the spot (parallel: 3 m along an exit path) and the policy parks from there.
It is logged under its own method name. The node brakes and holds once the car meets the training
success condition (episodes end there, so the policy never learned to stand still).

---

## 8. Useful commands

```bash
# Generate a scenario without launching (writes ~/.ros/signpark/scenario_<seed>/)
ros2 run signpark_gazebo make_scenario --seed 3 --force P03=back_in

# Regenerate placeholder sign images
ros2 run signpark_gazebo placeholder_signs

# Stop everything
pkill -f "gz sim"; pkill -f ros2; pkill -f rviz2
ollama stop qwen2.5vl:3b      # free GPU memory used by the VLM

# "park server not available": terminal 2 is not running or not ready yet.
# Nodes can't see each other: all terminals need the same ROS_DOMAIN_ID (default 0).
```

---

## Status

| Part | State |
|---|---|
| Simulator, lot generator, sensors | working |
| Planner parking, all four maneuvers | working: final run (lidar occupancy, seeds 1-3, 92 trials) parked 36/37 sign-aware attempts, median 0.04 m / 1.1°; the one failure (P06, seed 1, head-in) touched a neighbour and timed out. Earlier run (ground-truth occupancy): 72/72 |
| Sign reader (Ollama `qwen2.5vl:3b`) in the sim | working: 18/18 signs on seed 1, then parking on the VLM-read signs |
| E3 sign-aware vs. sign-blind | final run: sign-aware 39/40 correct (97.5%), sign-blind 18/40 (45%): parks head-in in back-in spots and parks in all 15 "no parking" spots |
| Lidar spot occupancy | working: 18/18 spots correct on each of seeds 1-3 after one drive down the aisle (`occupancy.py`) |
| E1 on **real** sign photos | waiting for photos in `src/signpark_gazebo/signs/<class>/` (only synthetic placeholders so far) |
| OCR baseline | code done; needs `sudo apt install tesseract-ocr` |
| RL policy (her_v7, 1M steps) | 2D success 85/72/48/8% from level 0/1/2/3 (aisle) starts. Gazebo, seed 1: standalone 0/12 from the aisle (planner 12/12), planner hand-off 11/12. Write-up: `docs/report_rl.md` |
| Voice + LLM spot selection | not started |

Results: `results/park_trials.csv` (trials after the fixes below),
`results/park_trials_2026-11-16_to_18_before_fixes.csv` (earlier tuning runs),
`results/e1_placeholders.csv`, `results/e1_sim_crops_seed1.csv`.

### Simulation fixes (2026-11-27)

- **Steering.** The Ackermann plugin's steering P gain (default 1) left the front wheels at about half
  the commanded angle at full lock when driving forwards. Now `steer_p_gain` is 12 and the car is
  rear-wheel drive with free front wheels, so the measured curvature matches the command forwards and
  in reverse. The old workarounds are gone (`reverse_steer_gain` 1.35 -> 1.0, planner turning-radius
  margin 0.5 m -> 0.2 m).
- **Final alignment.** The park server ends with short forward/reverse moves with the wheels turned,
  which fix the heading in the spot (collision-checked before each move). Replanning is used only
  when the position is off.
- **Sign textures.** Gazebo caches textures by file name, so `head_in/synthetic_0.png` and
  `back_in/synthetic_0.png` showed the same picture and many signs showed the wrong class. Each
  scenario now copies its sign images to `scenario_<seed>/signs/<class>__<file>`.
- **Sign reader.** One VLM request at a time (parallel requests only queued inside Ollama and made the
  measured latency grow from 2 s to 14 s during a scan).
