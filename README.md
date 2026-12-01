# SignPark

A car-like (Ackermann) robot in ROS 2 + Gazebo that reads parking signs with a local
vision-language model, finds free spots with its lidar, takes a typed request ("back in somewhere
near the entrance"), and parks the way the spot's sign requires (head-in, back-in, parallel, angled,
or refuses "no parking"). Two motion layers are compared: a Hybrid-A* planner and a learned RL
policy.

CSC 591 final project.

```
cameras -> sign reader (qwen2.5vl:3b) ─┐
lidar   -> occupancy estimator ────────┴─> lot map ─┐
typed request -> parser (same qwen2.5vl:3b) -> chooser ┴─> spot + sign -> goal pose -> planner (A) / RL policy (B)
```

| Package | What it does |
|---|---|
| `signpark_msgs` | Messages (`SpotInfo`, `LotState`, `SignReading`) and the `Park` action |
| `signpark_description` | Car model: dimensions, Ackermann steering, cameras, lidar (`config/car.yaml`) |
| `signpark_gazebo` | Parking-lot generator (random occupancy and signs per seed), Gazebo world, bridge, RViz; sign images (`signs/`: 24 real photos + synthetic placeholders) |
| `signpark_perception` | Sign reader (Ollama VLM / Claude / OCR), lidar occupancy (`occupancy.py`), lot map, sign-accuracy evaluation (E1) |
| `signpark_navigation` | Hybrid-A* planner (Nav2 Smac) + path tracker, `park` action server, scan route, batch trials + report (E2/E3) |
| `signpark_learning` | RL policy (SAC+HER): 2D training environment, Reeds-Shepp reward, training, evaluation, `rl_node` for Gazebo |
| `signpark_interaction` | Typed commands: a local LLM (Ollama) turns "back in near the entrance" into a request, a legal spot is chosen and parked in; E4 |

---

## 1. One-time setup

Tested on Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic.

### System packages

```bash
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz ros-jazzy-nav2-bringup \
                 ros-jazzy-nav2-smac-planner python3.12-venv python3-colcon-common-extensions
sudo apt install tesseract-ocr   # optional: only for the OCR baseline in E1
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
curl -fsSL https://ollama.com/install.sh | sh   # if Ollama is not installed (needs sudo)
ollama pull qwen2.5vl:3b                        # the only model needed: reads signs AND parses typed commands
ollama pull qwen2.5:3b qwen2.5:1.5b             # optional: text-only models, only for the E4 comparison
```

Without sudo (e.g. this ARM VM), install it in your home folder instead:

```bash
curl -fL -o /tmp/ollama.tar.zst https://github.com/ollama/ollama/releases/latest/download/ollama-linux-arm64.tar.zst  # -amd64 on x86
mkdir -p ~/.local/ollama && tar --zstd -xf /tmp/ollama.tar.zst -C ~/.local/ollama && rm /tmp/ollama.tar.zst
echo 'export PATH=$HOME/.local/ollama/bin:$PATH' >> ~/.bashrc && source ~/.bashrc
ollama serve > ~/.local/ollama/serve.log 2>&1 &      # start the server (once per boot)
```

Disk: Ollama 2.3 GB + 3.2 GB for `qwen2.5vl:3b`. Memory: the loaded VL model takes about 5 GB
while working (image buffers), so Gazebo + navigation + the model fit in 8 GB with ~1.7 GB left.
A second loaded model would not fit, which is one reason the system uses a single model.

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

When `scan_route` prints `scan done` and every sign is logged, park as in section 3 (or type a
request, section 7b). The scan ends at the far end of the aisle; if no path is found from there, the
park server first backs up along the aisle until the spot is 8 m ahead, then plans (adds ~1 min). The park
server now uses the signs the VLM read (a spot whose sign was not read yet is refused).
Earlier result (seed 1, synthetic placeholder signs, GPU machine): 18/18 signs read correctly,
~2 s per sign. The sign boards now show the real photos (section 5); this run has not been repeated
with them yet (see "What's left").

Score the crops afterwards (E1 on sim images):

```bash
python -m signpark_perception.eval_signs --crops ~/.ros/signpark/scenario_1/crops --backends ollama \
  --out results/e1_sim_crops_seed1.csv
```

---

## 5. Experiment E1: sign accuracy on real photos

24 openly licensed real photos (Flickr via Openverse, Wikimedia Commons), checked by hand:
4 back-in, 5 head-in, 4 angled, 2 parallel, 9 no parking. They include hard cases on purpose: blur,
rust, stickers, steep angles, a second sign in view, Dutch / Japanese / Indonesian text and a
symbol-only European no-stopping sign. Real parallel-parking signs are rare in open collections, so
that class has only 2 (both non-English).

- `src/signpark_gazebo/signs/<class>/real_*.jpg`: cropped to the sign. These are also the Gazebo sign
  textures: real photos replace the `synthetic_*` placeholders automatically.
- `src/signpark_gazebo/signs_full/<class>/real_*.jpg`: the uncropped photos (harder: the sign is a
  small part of a street scene).
- `src/signpark_gazebo/signs/ATTRIBUTION.md`: author, license and source of every photo (cite in the paper).

```bash
ollama serve &      # if Ollama is not already running
bash scripts/run_e1_real.sh       # both sets -> results/e1_real_signs.csv, results/e1_real_signs_full.csv, results/e1_real.log
python -m signpark_perception.eval_signs --dir src/signpark_gazebo/signs --backends ollama ocr   # + OCR (needs tesseract)
python -m signpark_perception.eval_signs --crops ~/.ros/signpark/scenario_1/crops --backends ollama  # sim camera crops
```

Images are downscaled to at most 768 px before they go to the VLM (the vision encoder's cost grows
with the pixel count; on this CPU-only VM that is ~14-27 s per sign crop and ~40 s per full photo).
Add `--include-synthetic` to also score the `synthetic_*` placeholders.

**Results (CPU-only VM):**

| Method | Input | Accuracy | Time per image | Notes |
|---|---|---|---|---|
| **qwen2.5vl:3b** | sign crops (24) | **23/24 (96%)** | 14-27 s | only error: "Please park nose to wall" read correctly but classified parallel |
| **qwen2.5vl:3b** | full photos (24) | **23/24 (96%)** | ~40 s | the same single error |
| Tesseract OCR + keyword rules | sign crops (24) | 9/24 (38%) | ~3 s | mostly fails to extract text (angles, wear, clutter, non-Latin); rules miss "FACE IN", "60° ANGLE ... FRONT TO KERB" -> head-in |
| Tesseract OCR + keyword rules | full photos (24) | 7/24 (29%) | ~6 s | |
| qwen2.5vl:3b | camera crops in the lot (21 crops of 18 signs) | 15/21 (71%) | ~60 s | small (~140 px) camera crops are the main gap; see section 7c |

The OCR keyword rules were written before the photos were collected and were not tuned on them.
Rows: `results/e1_real_signs*.csv` (VLM), `results/e1_ocr_signs*.csv` (OCR),
`results/demo_e2e/e1_sim_crops.csv` (camera crops). In the lot (section 7c) the map ended with
15/18 signs correct (2 "nose to wall" -> parallel, 1 unread), and no dangerous misreading.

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

**Results** (seeds 1-3, lidar occupancy, true signs; `results/evening/e2e3_report.txt`):

| | Trials | Parked | Correct | Median error |
|---|---|---|---|---|
| E2/E3 sign-aware (all) | 52 | 36/37 parking attempts | 51/52 | 0.04 m, 1.1° |
| E3 sign-aware | 40 | 24 (+15 correct refusals) | 39 (97.5%) | |
| E3 sign-blind | 40 | 38 | 18 (45%): head-in in all 5 back-in spots, parks in all 15 no-parking spots | |

The 3 real failures were head-in maneuvers into tight perpendicular spots (P06 seed 1 in both
modes, P02 seed 2 sign-blind): the tracker drifted on a multi-point maneuver, touched a neighbour and
timed out. The planned paths were collision-free.

`scripts/evening_experiments.sh` reruns the whole evaluation (2D RL evals, Gazebo RL vs. planner
comparison, E2/E3 on seeds 1-3) unattended; `scripts/gz_down.sh` stops every Gazebo / ROS node.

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
- **Action**: acceleration and steering angle. **Reward** (`--reward rs`, default):
  -0.3 × √(Reeds-Shepp distance to the goal's 0.12 m × 0.12 m × 3° tolerance box) (shortest
  forward/reverse path at the car's turning radius, `reeds_shepp.py`; `--rs-scale`, `--rs-power`),
  collision penalty (the car is stopped and put back), small gear-change penalty, +2 for parking
  within 0.20 m / 4° and stopped. `--reward highway` is
  highway-env's -(weighted Euclidean pose distance)^0.5, used for her_v1-v3: since a car cannot move
  sideways, it made stopping next to the goal the optimal policy for back-in, parallel and near
  misses (see the env.py docstring).
- **Algorithm**: SAC + HER (Stable-Baselines3) with a curriculum: start next to the goal (levels 0-2),
  then anywhere in the aisle in front of the spot (level 3, the deployment case). Promotion at 80%
  success, or after `--level-patience` steps at a level.
- **Randomization**: neighbor occupancy and car positions, steering gain and rate, acceleration,
  action delay, lidar noise/dropout, odometry noise.

```bash
python -m pytest src/signpark_learning/test -q               # environment + reward checks (29 tests)

# the final policy (her_v7): 1M steps, ~2.5 h on 4 CPU threads; --resume auto continues a stopped run
ros2 run signpark_learning train --name her_v7 --steps 1000000 --threads 4 --save-buffer --level-patience 150000
ros2 run signpark_learning train --name sac_check --algo sac --steps 200000 --max-level 0   # sanity check
tensorboard --logdir src/signpark_learning/policies/tb

ros2 run signpark_learning evaluate src/signpark_learning/policies/her_v7/final.zip --level 3 --plot results/rl_eval.png
ros2 run signpark_learning evaluate --random --episodes 3 --plot /tmp/random.png       # env check

# 2D lidar vs. Gazebo /scan (start sim.launch.py seed:=1 first)
ros2 run signpark_learning check_lidar --seed 1
```

Runs are saved to `src/signpark_learning/policies/<name>/` (`best.zip`, `final.zip`, checkpoints,
`args.json`, `best.json`, `state.json` + `replay_buffer.pkl` with `--save-buffer`). Training speed
on the 5-core VM: ~105-145 env steps/s (gradient updates dominate). `colab/train_colab.ipynb` runs
the same training on Google Colab, but a free T4 was **not** faster (2 slow vCPUs; the networks are
small, so the CPU-bound simulation and HER relabelling dominate).

**Results** (her_v7 `final.zip`; full write-up with the development history in `docs/report_rl.md`):
2D success 85 / 72 / 48 / 8% from level 0 / 1 / 2 / 3 (aisle) starts. Gazebo, seed 1, same aisle
start for every method: planner 12/12, standalone RL 0/12 (stops short), planner hand-off 11/12.

**In Gazebo** (sim + navigation + `lot_map` running as in section 3):

```bash
ros2 run signpark_learning rl_node --ros-args -p seed:=1 -p model:=src/signpark_learning/policies/her_v7/final.zip
# rl_handoff was evaluated with her_v3/final.zip (better near the spot than her_v7)
ros2 run signpark_navigation park P04 --method rl           # standalone policy (method B)
ros2 run signpark_navigation park P04 --method rl_handoff   # planner drives close, policy parks
ros2 run signpark_navigation run_trials P04 P05 L01 A02 --method rl_handoff --repeats 3
```

`rl_handoff` is a stop-gap while the standalone policy cannot yet park from aisle starts: the planner
drives to 4 m in front of the spot (parallel: 3 m along an exit path) and the policy parks from there.
It is logged under its own method name. The node brakes and holds once the car meets the training
success condition (episodes end there, so the policy never learned to stand still).

## 7b. Typed parking commands (LLM spot selection)

Type what you want instead of a spot id. Terminals 1-3 as in section 3, `ollama serve` running, then:

```bash
ros2 run signpark_interaction chat                                  # window with a text box (qwen2.5vl:3b)
ros2 run signpark_interaction chat --ros-args -p default_method:=rl_handoff
ros2 run signpark_interaction chat --ros-args -p parser:=keywords   # no LLM (baseline)
```

Examples: "back in somewhere near the entrance", "parallel park", "park in P4 with the learned
policy", "closest spot to me but not A01", "which spots are free?", "stop".

The request can choose the motion method ("with the learned policy" -> `rl`, "use the hand-off" ->
`rl_handoff`); otherwise `default_method` is used (planner). The RL methods also need `rl_node`
running (section 7). Only the planner path has been tested end to end in Gazebo so far.

How it works (`signpark_interaction/commands.py`): the model (the same `qwen2.5vl:3b` that reads the
signs) only turns the text into a structured
request (`action, spot_id, maneuver, near, method, avoid`), constrained to a JSON schema. A
deterministic chooser then picks the spot from the live lot map: the sign must be read and allow
parking, the lidar must have seen the spot and found it free (an unseen spot is never assumed
free), the sign must match the requested maneuver, ranked by the distance criterion. So the model can misunderstand a request but can never send the car into an
occupied or "no parking" spot. A named spot that is not allowed is refused with the reason and the
nearest alternative. The chosen spot is highlighted in RViz.

**E4** (offline, no Gazebo; 34 tuning + 16 held-out commands, scored on the 3 scenarios):

```bash
ros2 run signpark_interaction eval_commands                         # the system's model (qwen2.5vl:3b)
ros2 run signpark_interaction eval_commands --models qwen2.5vl:3b qwen2.5:3b qwen2.5:1.5b --direct   # full comparison
```

| System | Spot correct (tuning / held-out) | Illegal spot | Median latency |
|---|---|---|---|
| Keyword rules | 73% / 54% | 3% / 2% | 0 s |
| qwen2.5:1.5b (text) + chooser | 88% / 96% | 3% / 0% | 0.6 s |
| qwen2.5:3b (text) + chooser | 95% / 100% | 3% / 0% | 1.1 s |
| **qwen2.5vl:3b + chooser (used)** | **98% / 100%** | 2% / 0% | 1.3 s |
| qwen2.5:3b picks the spot itself | 36% / 28% | 43% / 47% | 0.7 s |

The vision model parses typed requests as well as the text-only model of the same size (it is built
on it), so the system uses one model for signs and commands. "Illegal" for the chooser systems
means a legal spot with the wrong maneuver after a misparse. Rows: `results/e4_commands.csv` (text
models), `results/e4_commands_vl.csv` (VL model), `results/e4_commands_prompt_v1.csv` (first prompt).
In Gazebo (VL model, CPU shared with the simulator) a request takes ~3.5 s: "parallel park please,
closest to me" -> L01, parked 0.08 m / 1.1°.

## 7c. Full demo test (typed requests -> park, planner and RL)

```bash
ollama serve &                     # if not running
bash scripts/demo_e2e.sh 1         # ~1 h on the CPU-only VM -> results/demo_e2e/transcript.txt
```

Seed 1, everything live: Gazebo, navigation, `lot_map` with **VLM-read** signs (no ground truth),
the sign reader, `rl_node` (her_v3, for the hand-off). The script types requests through the same node
the chat window uses: two requests before the scan (nothing may be assumed free), the scan drive,
then one park per maneuver with the planner and one with the RL hand-off. It also scores the sign
crops the camera saved (`results/demo_e2e/e1_sim_crops.txt`).

**Result (2026-12-01):** signs read in the lot 15/18 (P01 and P04, the "Please park nose to wall"
photo, read as parallel; P08 left unread), occupancy 18/18; 7 of 8 parks:

| | Back-in | Head-in | Parallel | Angled |
|---|---|---|---|---|
| Hybrid-A* | P02 0.03 m (from the end of the aisle) | P06 failed (known tracking issue) | L01 0.10 m | A01 0.03 m |
| RL hand-off | P05 0.07 m | P04 0.08 m (sign misread as parallel; same nose-in pose) | L01 0.22 m | A01 0.06 m |

Requests took 7-10 s to understand. Refusals worked ("park in P09" -> no parking).

**Machine-dependent notes** (measured on the 8 GB, 5-core, CPU-only VM; on a machine with more RAM
or an NVIDIA GPU the memory step is unnecessary and sign reading is much faster, ~2 s per sign on a GPU):
- **Below ~12 GB of RAM:** unload the model once after the scan, before typing requests:
  `ollama stop qwen2.5vl:3b` (the script does this automatically below 12 GB; `--low-memory on|off`
  overrides). Reading 18 images grows the model to ~5 GB; Gazebo then swaps and every maneuver times
  out (seen in this run before the fix). `keep_alive 0` is not a fix (Ollama hung on unload).
  With plenty of RAM, the text-only `qwen2.5:3b` can also be used for requests
  (`chat --ros-args -p model:=qwen2.5:3b`), but one model is simpler and was as accurate (E4).
- Avoid P06 head-in on seed 1: "head in, far from the entrance" picks it and the tracker fails
  there; "head in near the entrance" picks P04.
- Sign reading on the CPU-only VM: ~70-110 s per sign while Gazebo runs (~25 min per scan).

---

## 8. Useful commands

```bash
# Generate a scenario without launching (writes ~/.ros/signpark/scenario_<seed>/)
ros2 run signpark_gazebo make_scenario --seed 3 --force P03=back_in

# Regenerate placeholder sign images
ros2 run signpark_gazebo placeholder_signs

# Stop everything
bash scripts/gz_down.sh            # or: pkill -f "gz sim"; pkill -f ros2; pkill -f rviz2
ollama stop qwen2.5vl:3b           # unload a model (frees ~3 GB of RAM)
ollama ps                          # which models are loaded

# Tests (no ROS needed)
python -m pytest src/signpark_learning/test src/signpark_interaction/test -q   # 36 tests

# "park server not available": terminal 2 is not running or not ready yet.
# Nodes can't see each other: all terminals need the same ROS_DOMAIN_ID (default 0).
```

---

## Status

| Part | State |
|---|---|
| Simulator, lot generator, sensors | working; scenarios for a seed are fixed (do not depend on the sign images; test `test_scenarios_do_not_depend_on_sign_images`) |
| Planner parking, all four maneuvers | working: E2/E3 (lidar occupancy, seeds 1-3, 92 trials) parked 36/37 sign-aware attempts, median 0.04 m / 1.1°; the one failure (P06 seed 1, head-in) touched a neighbour and timed out. Planning time: median 0.09 s, max 0.5 s (77 goals) |
| Parking right after the scan drive | working: when no path is found from the far end of the aisle, the car backs up straight until the spot is 8 m ahead and replans (`park_server.reposition`). Verified: P02 back-in 0.07 m, L01 parallel 0.04 m, A02 angled 0.05 m (`scripts/test_aisle_end.sh`) |
| Lidar spot occupancy | working: 18/18 spots correct on each of seeds 1-3 after one drive down the aisle |
| E1 sign reading, real photos | VLM 23/24 on sign crops and on full photos (`qwen2.5vl:3b`, zero-shot; the one error is "Please park nose to wall" -> parallel); OCR baseline 9/24 and 7/24; camera crops in the lot 15/21 |
| Sign reading in the lot (sign_reader + scan) | real-photo boards, seed 1, this VM: 15/18 (2 "nose to wall" read as parallel, 1 unread), no dangerous misread; ~70-110 s per sign while Gazebo runs (section 7c) |
| Full demo (typed requests -> park) | 7/8 parks, one per maneuver with the planner and the RL hand-off (section 7c) |
| E3 sign-aware vs. sign-blind | sign-aware 39/40 correct (97.5%), sign-blind 18/40 (45%): head-in in back-in spots, parks in "no parking" spots |
| RL policy (her_v7, 1M steps) | 2D success 85/72/48/8% from level 0/1/2/3 (aisle) starts. Gazebo seed 1: standalone 0/12 from the aisle (planner 12/12), planner hand-off 11/12. Write-up: `docs/report_rl.md` |
| Typed commands (E4) | working with the single VL model: 98% / 100% correct spot (tuning / held-out), never an occupied, unseen or no-parking spot; in Gazebo "parallel park please, closest to me" -> L01, 0.08 m |
| Tests | 38 (`python -m pytest src/signpark_learning/test src/signpark_interaction/test -q`) |

## What's left (code and verification)

Not counting the paper (author names, workload split, page count in Overleaf). Nothing here is
needed for the results; in order of value:

1. **Sign misreads in the lot (optional).** A geometry check in `lot_map` would turn impossible
   readings ("parallel" on a perpendicular spot, as P01/P04) into "unknown" / a re-query. P08's crop
   is legible ("PARK FACE IN ONLY") but comes back "unknown" (reproduced offline on both crops; the
   full photo is read correctly): larger camera crops would likely fix it.
2. **Typed commands with the standalone RL method** ("with the learned policy"). The hand-off was
   run end to end (section 7c); standalone RL stops short from the aisle anyway (0/12).
3. **Head-in from the end of the aisle.** The reposition fallback was verified for back-in,
   parallel and angled, not head-in.
4. **Optional:** more real parallel / back-in sign photos (2 and 4 now); E2/E3 on more seeds.

**Decided not to fix: head-in tracking failures (P06 seed 1, P02 seed 2).** On tight multi-point
head-in maneuvers the tracker drifts and touches a neighbour (the planned paths are collision-free).
It is 3 of 92 E2/E3 trials, documented in the paper as a limitation with the likely fix (replan when
the cross-track error grows). Any tracker change would invalidate the recorded E2/E3 and RL
comparison results and need a full rerun, for at most a few points. For a demo, avoid P06 on seed 1.

Results: `results/park_trials.csv` (E2/E3; `results/evening/` has the reports),
`results/rl_comparison.csv` (RL vs. planner in Gazebo), `results/e1_real_signs.csv`,
`results/e1_real_signs_full.csv` (E1), `results/e4_commands*.csv` (E4),
`results/aisle_end/`, `results/chat_test/` (Gazebo checks of the fixes above).

### Fixes (2026-11-27 to 11-30)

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
  measured latency grow from 2 s to 14 s during a scan). Images are downscaled to at most 768 px.
- **Smac inflation.** `cost_scaling_factor` 8.0 -> 1.8, so the cost at the footprint's circumscribed
  radius stays above Smac's threshold (otherwise: "Inflation layer ... not set sufficiently").
- **Parking after the scan drive.** From the far end of the aisle one search (turn around + 36 m +
  maneuver) exceeded Smac's iteration budget ("no path found"); the park server now backs up along
  the aisle and replans (see Status).
- **Scenarios.** Adding real sign photos had changed every seed's signs and occupancy (the image draw
  shared the random stream); images now use their own stream, and seeds 1-3 are identical to the
  ones all results were recorded on.
- **Unseen spots.** The typed-command chooser never treats a spot the lidar has not seen as free.
