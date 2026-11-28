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
| `signpark_learning` | RL policy (SAC+HER), not written yet |
| `signpark_interaction` | Voice/LLM spot selection, not written yet |

---

## 1. One-time setup

Tested on Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

### System packages

```bash
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-nav2-bringup \
                 ros-jazzy-nav2-smac-planner python3-venv python3-colcon-common-extensions
sudo apt install tesseract-ocr   # only needed for the OCR baseline
```

### Python venv

```bash
cd ~/Documents/gitprojects/coursework/ParkSign
deactivate 2>/dev/null                       # leave any other venv (e.g. pytorch) first
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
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

Run these in **every** terminal before any other command:

```bash
cd ~/Documents/gitprojects/coursework/ParkSign
deactivate 2>/dev/null
source .venv/bin/activate
source /opt/ros/jazzy/setup.bash
source install/setup.bash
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

## 7. Useful commands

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
| Planner parking, all four maneuvers | working: 87 trials on seeds 1-3; all 72 parking attempts succeeded within 0.13 m / 1.5° (median 0.04 m, 1°), 0 collisions; the other 15 were correct "no parking" refusals |
| Sign reader (Ollama `qwen2.5vl:3b`) in the sim | working: 18/18 signs on seed 1, then parking on the VLM-read signs |
| E3 sign-aware vs. sign-blind | sign-aware 100% correct behaviour, sign-blind 54% (wrong way in back-in spots, parks in "no parking" spots) |
| E1 on **real** sign photos | waiting for photos in `src/signpark_gazebo/signs/<class>/` (only synthetic placeholders so far) |
| OCR baseline | code done; needs `sudo apt install tesseract-ocr` |
| RL policy, voice + LLM spot selection | not started |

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
