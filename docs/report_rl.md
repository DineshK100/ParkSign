# Learned Parking with Reinforcement Learning (Method B)

> Every number in this section comes from the training logs in
> `results/her_v*.log`, the evaluation outputs, or the Gazebo trial logs.

## 1. Goal and scope

Method B replaces the Hybrid-A* planner (method A) with a learned policy that maps sensor readings
directly to steering and acceleration commands. As in the proposal, the policy is

- **goal-conditioned:** the sign only changes the goal pose (for back-in, the heading is flipped by
  180°), so one policy covers all four maneuver types: head-in, back-in, parallel and angled;
- **trained in a fast 2D environment** and then deployed unchanged in Gazebo, because training
  directly in Gazebo is far too slow on our VM (about 0.7× real time);
- **trained with Soft Actor-Critic (SAC) and Hindsight Experience Replay (HER)** using
  Stable-Baselines3.

The aim is not to beat the planner but to compare the two approaches fairly on the same car, lot,
sensors and success criteria, and to understand where and why the learned policy fails.

## 2. Training environment

### 2.1 Shared sources of truth

The 2D environment (`signpark_learning/sim.py`, `env.py`) is built from the same sources as the
Gazebo world, so the two cannot drift apart:

| Component | Source shared with Gazebo / planner |
|---|---|
| Car dimensions, wheelbase (2.7 m), steering limit (0.6 rad, min turning radius 3.95 m) | `car.yaml` |
| Lot layout, spots, parked cars, walls, curb, sign posts | `lot.yaml` + scenario generator + `world_gen.obstacles()` |
| Collision check (rotated-rectangle SAT) | `signpark_gazebo/collision.py` (also used by the park server to score trials) |
| Goal pose per sign class | `maneuver.park_goal()` (also used by the planner) |

### 2.2 Vehicle model

A kinematic bicycle model at the rear axle (base_link), integrated exactly along arcs with a 0.1 s
control step (4 substeps). Actuators are rate-limited like the real car: speed up to 1.2 m/s forward
and 0.8 m/s in reverse, acceleration ≤ 1 m/s², steering rate ≤ 1.5 rad/s. On a collision the car is
put back to its last free pose and stopped. The episode continues, which lets the policy learn from
contacts without ending every attempt.

### 2.3 Observation and action

All poses are expressed in the target spot's frame:

- `observation`: speed, steering angle, and 36 lidar sectors (minimum range per 10° sector, /10 m);
- `achieved_goal` / `desired_goal`: car pose and goal pose as [x/10, y/10, cos θ, sin θ];
- action: [acceleration, steering angle] ∈ [-1, 1]².

**Lidar fidelity.** The sim casts Gazebo's exact beam pattern (360 beams, 1° apart, mounted 1.35 m
ahead of the rear axle at 1.35 m height) and reduces it with the same `scan_to_sectors()` function the
ROS node uses. Two details mattered:

- the 0.15 m curb is invisible to a lidar mounted at 1.35 m, so it collides but is not seen;
- thin sign posts are missed between beams unless the beam pattern matches Gazebo's exactly.

A validation tool (`check_lidar`) teleports the Gazebo car to test poses and compares the real scan
with the simulated one. Matching the beam pattern and the posts' visual size reduced the
95th-percentile sector error from 0.85 m to 0.033 m.

### 2.4 Success, randomization

**Success:** the car ends within 0.20 m and 4° of the goal and is moving slower than 0.15 m/s. This
is slightly stricter than the Gazebo park server's 0.25 m / 5°.

**Domain randomization** per episode, to narrow the sim-to-Gazebo gap:

- which neighbouring spots are occupied (20–70%), and parked-car position, size and heading jitter;
- steering gain (0.92–1.05), steering rate, acceleration scale (0.8–1.2) and a 0–1 step action delay;
- lidar noise (σ = 3 cm), 1% sector dropout, and odometry noise.

## 3. Learning algorithm

SAC with HER ('future' strategy, 4 relabelled goals per transition) suits this task well. Reaching
a parking pose is a sparse event, but HER turns every failed attempt into a successful one for the
pose the car actually reached, so the critic gets useful targets from the start.

| Hyper-parameter | Value |
|---|---|
| Networks (actor, 2 critics) | 3 × 256 units |
| Learning rate / batch / buffer | 1e-3 / 512 / 300k |
| γ / τ | 0.98 (v1–v4), 0.99 (v5–v7) / 0.05 |
| Parallel envs / gradient steps | 4 / 2 per env round (0.5 updates per env step) |
| Episode length | 400 steps (40 s) |
| Evaluation | every 50k steps, deterministic, 10 episodes per case from level-3 (aisle) starts on fixed seeds; collisions end the episode |

**Compute.** The whole project ran on a 5-core VM without a GPU, at about 50–90 environment steps
per second. Gradient updates dominate the cost (about 20 ms each). We also profiled a free Colab T4.
It was no faster, because it has only two slow CPU cores and the networks are small: the 2D
simulation, HER relabelling and Python overhead dominate, not the matrix maths. Training therefore
stayed on the VM. The profiling did lead to one useful optimization: computing the reward for one
pose with plain-Python maths instead of numpy (57× faster per call).

## 4. Curriculum

Starting from the aisle, random exploration almost never parks the car. Training therefore uses a
curriculum over the start pose. The level goes up when the success rate over the last 300 episodes
at that level reaches 80%. 30% of episodes are drawn from lower levels, so earlier skills are not
forgotten.

| Level | Perpendicular / angled start | Parallel start |
|---|---|---|
| 0 | 1–2 m out of the spot, ±0.1 m lateral, ±5° | 0.5–2 m along a simulated exit path |
| 1 | 1.5–3.5 m out, ±0.35 m, ±15° | 2–4.5 m along the exit path |
| 2 | 3–5 m out, ±0.8 m, ±45° | 4.5–9 m along the exit path |
| 3 | anywhere in a 12 m aisle window in front of the spot, heading ±15° along the aisle (the deployment case) | 13 m aisle window beside the spot, ±10° |

The final run adds a **level patience** rule: after 150k steps at a level, the level goes up even
without 80% success. This guarantees that a fixed-budget run spends most of its time on the
deployment start distribution.

## 5. Development history

Seven training runs were needed. Each fixed one problem and exposed the next. They are summarized
first, then described in turn.

| Run | Steps | Change | Finding |
|---|---|---|---|
| `her_v1` | 0–400k | baseline: highway-env reward, starts around the goal | level 0 plateaued at ~65%: near misses inside the spot |
| `her_v2` | 400–495k | starts *outside* the spot | head-in/back-in/angled 100% at level 0; parallel 0% |
| `her_v3` | 495–927k | parallel starts along an exit path | parallel solved near the spot; level 2 plateaued at ~76%; ≤25% from the aisle |
| `her_v4` | 927–987k | skip to level 3 | ~20–30% training success, 5% eval |
| `her_v5` | 987k–1.19M | time cost, larger success/collision weights on the trained model | the policy froze (0% eval) |
| `her_v6` | 0–500k (fresh) | **Reeds-Shepp distance** reward | no stopping trap; slow, near misses at levels 1–2 |
| `her_v7` | 0–1M (fresh) | √ of the Reeds-Shepp distance; level patience | final policy: 85 / 72 / 48 / 8% success at levels 0–3 |

### 5.1 her_v1: starts around the goal, and near misses

The first design followed highway-env's parking task: reward = −‖W·(achieved − desired)‖^0.5
(weights 1, 1, 0.3, 0.3 on x, y, cos θ, sin θ), plus a success bonus and a collision penalty. Level-0
starts were small random offsets around the goal, including lateral offsets *inside* the spot.

Level 0 plateaued at about 65% success. The failures were near misses: the car ended 0.22–0.30 m to
the side of the goal, shuffling back and forth. **A car cannot move sideways.** Removing a 0.25 m
lateral offset inside a spot requires pulling out several metres and re-entering, which the policy
had no reason to discover.

### 5.2 her_v2: starts outside the spot, and the parallel problem

Levels 0–2 were changed to start the car *outside* the spot on the way in, where lateral error is
corrected on approach, as a driver does. Head-in, back-in and angled immediately reached 100% at
level 0. **Parallel stayed at 0%** for about 95k steps. In the evaluation plots the car always sat
right next to the parallel spot, 0.35–0.8 m out, nudging back and forth. Shifting a car sideways by
half a metre needs an S-maneuver, and every step of that maneuver first *increases* the Euclidean
distance to the goal.

### 5.3 her_v3: exit-path starts, and the level-2 plateau

Parallel starts were replaced by points on a simulated **exit path**: from the parked pose, optionally
reverse a little, then a forward arc toward the aisle, a counter-steer arc and a straight. Reversed
in time this is a textbook parallel-parking maneuver, so every start is solvable, and the path is
collision-checked every 5 cm. Parallel became the *best* maneuver near the spot. Training passed
level 0 (20k steps after the change) and level 1 (by 627k steps), then plateaued at level 2 at about
76% (head-in/back-in about 67%). From aisle starts the best evaluation was 25%, almost all of it
angled spots.

The level-2 failures were the same trap again: the car entered the spot slightly offset or at a steep
angle and stopped, because fixing it meant leaving the spot first.

### 5.4 Diagnosis: the Euclidean reward makes stopping optimal

The repeated pattern has one cause. With γ = 0.98 and the her_v1–v3 reward, consider a near miss
0.3 m to the side of the goal:

- staying there forever costs ≈ −0.17 / (1 − 0.98) ≈ **−9**;
- the 60-step pull-out-and-re-enter maneuver costs ≈ **−17**, even counting the success bonus,
  because the distance grows while the car pulls out.

**Sitting next to the goal is the optimal policy under this reward.** The policy was not failing to
explore; it was optimizing the reward we gave it. This is a property of non-holonomic vehicles that
highway-env's task largely avoids, since its goals rarely require moving away first. Our four spot
types do: back-in (drive past, then reverse in), parallel (pull alongside, then reverse in) and any
near-miss correction. The aisle-start results match this exactly: angled (drive straight in) reached
50–90%; head-in 0–10%; back-in and parallel 0%.

### 5.5 her_v4 and her_v5: two failed shortcuts

- **her_v4** resumed her_v3 directly at level 3. Training success there stayed around 20–30%.
- **her_v5** kept the Euclidean distance but added a constant time cost, raised the success bonus
  and the collision penalty to 5, and switched γ to 0.99, all on the *already-trained* model. Within
  200k steps the deterministic policy froze in place (0% success, 0–5% collisions in evaluation:
  in the trajectory plots the car barely moved from its start).

  Two lessons came from this. First, swapping the reward under a trained critic invalidates all of
  its value estimates at once. Second, a collision penalty charged on every contact step makes doing
  nothing the safest action when success is rare. From then on every reward change was trained from
  scratch.

### 5.6 her_v6: a Reeds-Shepp reward

The fix is to measure distance the way the car can actually move. The **Reeds-Shepp distance** is the
length of the shortest path between two poses for a car with a minimum turning radius that can drive
forward and in reverse. It is the same motion model the Hybrid-A* planner uses. The reward became

  r = −0.1 · d_RS(car → goal tolerance box) − collision − 0.1 · gear change, + 2 on success.

Properties and checks:

- **No stopping trap (ignoring obstacles).** Along the optimal path, d_RS shrinks by exactly the
  distance driven. We verified this numerically with a Bellman test on 1,500 random poses: no move of
  length ε lowers d_RS by more than ε, and from every pose some move lowers it by about ε. A near
  miss 0.3 m to the side now scores d_RS ≈ 2.4 m (Euclidean: 0.3 m), so it is no longer "almost
  there".
- **Tolerance box.** d_RS is measured to the edge of a 0.12 m × 0.12 m × 3° box around the goal.
  Without it, the reward would demand more precision than success requires: a 5 cm lateral offset
  alone is 1.26 m of Reeds-Shepp distance.
- **HER-compatible.** d_RS depends only on the achieved and desired poses, so relabelled goals get
  correct rewards. The implementation is vectorized for HER batches, plus a scalar version for single
  steps.

her_v6 learned level 0 in 83k steps and got through every level without freezing. However, level 1
took 250k steps and level 2 plateaued at about 50%, with head-in/back-in around 35–50%. Plots of the
failures showed two remaining issues:

1. **Near misses with rocking.** The car stopped 0.3–0.6 m along the spot axis or a few degrees off,
   rocking back and forth (up to 107 gear changes in one episode). With a linear scale, 0.3 m short of
   the goal costs only −0.03 per step, too weak to matter next to SAC's entropy bonus.
2. **Freezing at steep starts next to parked cars.** d_RS ignores obstacles, so when the shortest
   path runs through a neighbour, the real path is a detour that raises d_RS first.

### 5.7 her_v7: √ shaping and the final run

her_v7 uses r = −0.3 · √d_RS. Any increasing function of d_RS keeps the no-trap property, and the
square root (like highway-env's p = 0.5) makes the last decimetres count:

| Situation | d_RS | her_v6 reward / step | her_v7 reward / step |
|---|---|---|---|
| 0.4 m short of the goal | 0.28 m | −0.03 | −0.16 |
| 6° heading error | 0.21 m | −0.02 | −0.14 |
| 0.3 m to the side | 2.37 m | −0.24 | −0.46 |
| aisle start | 12 m | −1.2 | −1.04 |

Run side by side with her_v6 over the same steps (200–240k), both reached 60% at level 1. her_v7 was
better on head-in/back-in (67% vs. 57%), and in its level-2 evaluations her_v6's failures were mostly
the near misses that √ shaping targets. her_v7 was therefore kept, given the level-patience rule, and
trained to 1M steps (about 2.5 h of wall time at 105–145 steps/s on 4 CPU threads). It spent 85k
steps at level 0 (promoted by the 80% rule), and 150k each at levels 1 and 2 (both promoted by
patience, at 51% and 46% windowed success). It then spent the remaining 615k at level 3, where
30% of episodes still come from the lower levels. The periodic level-3 evaluations (40 episodes
every 50k) changed character rather than level. At 300k it collided in 35% of aisle starts. From
600k on, collisions were 0–2.5%, but success stayed at 5–7.5%: the policy learned to avoid the
parked cars before it learned to complete a long maneuver from the aisle. The final model
(`final.zip`, 1M steps) beat the best-checkpoint model on the 100-episode level-3 test (8% vs. 5%,
both with 0% collisions) and is the one evaluated below.

## 6. Deployment in Gazebo

`rl_node` runs the policy in ROS 2. It subscribes to `/odom` and `/scan`, builds exactly the training
observation (same frame transform, same `scan_to_sectors()` reduction), runs the policy every 0.1 s
of *simulation* time (Gazebo runs at about 0.7× real time), integrates the action with the training
actuator limits, and publishes `/cmd_vel`. The park server sends the goal on `/signpark/rl_command`,
supervises the run and scores it exactly like a planner run: odometry, the same collision checker,
0.25 m / 5° tolerance.

One sim-to-Gazebo gap appeared immediately. Training episodes *end* on success, so the policy never
learned to stand still. In Gazebo it reached 3 cm / 1° and then rocked back and forth until the
timeout. The node therefore brakes and holds once the training success condition is met.

**Planner hand-off (`rl_handoff`).** As an intermediate option, the planner drives to a pose near the
spot and the policy parks from there. Handing over 4 m in front of the spot, the her_v3 policy parked
100% of head-in, back-in and angled cases in 2D (30 runs each). For parallel the policy is sensitive
to where it takes over:

| Hand-off point (m along the exit path) | 3.0 | 3.5 | 4.0 | 6.5 | 7.0 |
|---|---|---|---|---|---|
| 2D success (30 runs) | 100% | 77% | 27% | 67% (33% collisions) | 47% (53% collisions) |

The default parallel hand-off is therefore 3 m, where the planner has done most of the maneuver.

## 7. Results

### 7.1 Success versus start distance (2D, final policy, 25 episodes per case)

| Level | Head-in | Back-in | Parallel | Angled | Collisions |
|---|---|---|---|---|---|
| 0 (starts at the spot) | 84% | 88% | 92% | 76% | 7% |
| 1 | 68% | 44% | 96% | 80% | 7% |
| 2 | 40% | 12% | 80% | 60% | 17% |
| 3 (aisle) | 0% | 0% | 0% | 32% | 0% |

When it succeeds, the final position error is 0.10–0.15 m and the heading error 1.5–2°, with on
average 0.5–1.2 gear changes. Success falls steadily with start distance. Parallel, the hardest case
for a planner, is the policy's best maneuver up to level 2, because of the exit-path starts. Back-in
falls fastest. From the aisle only angled spots, which need no reversing, are ever reached. Plots:
`results/evening/rl_eval_final_level3.png`.

### 7.2 Gazebo: planner vs. RL vs. hand-off (seed 1, same aisle start 5 m before each spot, 3 runs each)

| Method | Head-in P04 | Back-in P05 | Parallel L01 | Angled A02 | Pos. error | Heading error | Gear changes | Time |
|---|---|---|---|---|---|---|---|---|
| Planner (Hybrid-A*) | 3/3 | 3/3 | 3/3 | 3/3 | 0.04 m | 0.9° | 3.5 | 22.8 s |
| RL (standalone, her_v7) | 0/3 | 0/3 | 0/3 | 0/3 | – | – | – | timeout (90 s) |
| RL hand-off (her_v3) | 3/3 | 3/3 | 2/3 | 3/3 | 0.09 m | 2.0° | 2.0 | 21.5 s |

Errors, gear changes and times are medians over parked runs; there were no collisions except
the one noted below. Spot occupancy came from the lidar estimator (18/18 spots correct after one
drive down the aisle).

- **Standalone RL.** The runs reproduced the 2D aisle result: none parked. At angled A02 (32%
  from the aisle in 2D) the policy drove into the spot and stopped at 0.28–0.31 m and 5.5–6.2°,
  just outside the 0.25 m / 5° tolerance, and stayed there. At P04, P05 and L01 it turned toward
  the spot and then stopped 5.5–8.5 m short without ever reversing (0 gear changes). This is the
  same behaviour that keeps it at 0% for those maneuvers from the aisle in 2D. Away from the training
  start distribution, a policy that has learned "don't collide" but not the full maneuver settles
  into a standstill. The runs were fully deterministic: all three repeats of each spot ended within
  a few centimetres of each other.
- **Hand-off.** With the planner covering the aisle part, the learned policy parked 11 of 12 runs,
  about twice as far from the goal as the planner but with fewer gear changes and the same total
  time. The one failure (L01) happened in the planner's exit-path segment, before the policy took
  over. It touched the neighbouring car and timed out, so it is a hand-off-path failure, not a
  policy failure.

## 8. Discussion

The headline result is negative, and clearly so. In Gazebo the standalone policy parked 0 of 12
runs from the aisle, against 12 of 12 for Hybrid-A*. The development history explains why, and it
shows where a learned parker is and is not competitive.

- **Why the planner wins on reliability.** The planner searches explicitly over the same kinematics
  with exact obstacle knowledge, so multi-point turns are routine for it. The policy has to discover
  them through reward. Within a CPU budget of about 1M steps it learns the "easy" geometry
  (driving forward into angled spots) far better than the maneuvers that start by moving away from
  the goal.
- **Reward design dominated the outcome.** Every major failure traced back to the reward or the start
  distribution, not the learning algorithm: the Euclidean stopping trap, the weak near-goal signal,
  and the frozen policy. The Reeds-Shepp reward is the main technical contribution of this part. It
  removes the kinematic trap provably (and was verified numerically) and keeps HER relabelling exact.
- **What the policy does well.** Near the spot it is competent. It parks 85% of level-0 starts and
  72% of level-1 starts, and parallel parking, the planner's slowest maneuver (9 gear changes,
  40 s in Gazebo), is the policy's *best* case (92–96%) because of the exit-path starts. When it
  succeeds it is precise (0.10–0.15 m, about 2°) and quick. Taking over 4 m from the spot (3 m for
  parallel), it parked 11/12 Gazebo runs with fewer gear changes than the planner. The learned
  part works, but only over a short horizon.
- **Why it fails from the aisle.** Success falls from 85% to 8% as the start moves from the spot to
  the aisle, and the failure is a standstill, not a crash. The policy turns toward the spot and
  stops. A long maneuver that begins by moving *away* from the goal (driving past a back-in spot
  before reversing) is rarely discovered by exploration. A 30% replay of easier levels keeps the
  short-horizon skills but does not bridge the gap. A02, the one aisle case it attempts, ended 6 cm
  and 1° outside the tolerance in Gazebo. Training episodes end on success, so the policy has no
  incentive to refine a pose that is "almost there" once its learned value says it is close.
- **Limitations.**
  - The shaping ignores obstacles, which leaves smaller traps next to parked cars.
  - Collisions do not end training episodes, so the policy is less afraid of contact than the
    evaluation is.
  - 1M steps is small for a four-maneuver, goal-conditioned task.
  - Results come from one Gazebo scenario seed.
- **Future work.**
  - An obstacle-aware cost-to-go, e.g. a Hybrid-A* distance field computed per episode.
  - Seeding the replay buffer with planner demonstrations, keeping the deployed policy standalone.
  - Terminal collisions with a calibrated penalty.
  - Residual RL on top of the planner.
  - Longer training.

## 9. Reproducing

```bash
python -m pytest src/signpark_learning/test -q                       # environment + reward checks
ros2 run signpark_learning train --name her_v7 --steps 1000000 --level-patience 150000 --save-buffer
ros2 run signpark_learning evaluate src/signpark_learning/policies/her_v7/best.zip --level 3 --plot out.png
ros2 run signpark_learning rl_node --ros-args -p seed:=1 -p model:=<model.zip>
ros2 run signpark_navigation run_trials P04 --method rl --spawn 7.1 -0.5 0.0 --repeats 3
bash scripts/evening_experiments.sh        # the full evaluation + Gazebo comparison + E2/E3
```
