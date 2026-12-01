"""End-to-end demo test: typed requests -> VLM-read signs + lidar lot map -> park (planner and RL).

Drives the same ChatNode the chat window uses (no window), step by step, and writes a transcript.
Started by scripts/demo_e2e.sh, which launches the simulator, navigation, lot_map (signs from the VLM),
the sign reader and rl_node first.

    python3 scripts/demo_e2e.py --seed 1 --out results/demo_e2e
"""
import argparse
import json
import math
import os
import queue
import subprocess
import threading
import time
import urllib.request

import rclpy
import yaml
from nav_msgs.msg import Odometry

from signpark_interaction.chat_ui import ChatNode

PARKABLE = ('head_in', 'back_in', 'parallel', 'angled')
SPAWN = (-6.0, -1.5, 0.0)


class Demo:
    def __init__(self, seed, out, append=False):
        self.seed, self.out = seed, out
        os.makedirs(out, exist_ok=True)
        self.tf = open(os.path.join(out, 'transcript.txt'), 'a' if append else 'w')
        self.q = queue.Queue()
        self.node = ChatNode(self.q)
        self.speed = 0.0
        self.node.create_subscription(Odometry, '/odom', self.on_odom, 10)
        threading.Thread(target=rclpy.spin, args=(self.node,), daemon=True).start()
        sc = yaml.safe_load(open(os.path.expanduser(f'~/.ros/signpark/scenario_{seed}/scenario.yaml')))
        self.truth = {s['id']: (s['sign_class'], s['occupied']) for s in sc['spots']}
        self.results = []
        self.t0 = time.time()

    def on_odom(self, m):
        self.speed = abs(m.twist.twist.linear.x)

    def log(self, text):
        line = f'[{time.time() - self.t0:6.0f}s] {text}'
        print(line, flush=True)
        self.tf.write(line + '\n')
        self.tf.flush()

    def drain(self, t=0.5):
        msgs, end = [], time.time() + t
        while time.time() < end:
            try:
                tag, text = self.q.get(timeout=0.2)
                msgs.append(text)
                self.log(f'    {text}')
            except queue.Empty:
                pass
        return msgs

    def mem(self):
        out = subprocess.run(['free', '-m'], capture_output=True, text=True).stdout.split('\n')[1].split()
        self.log(f'  memory: {out[2]} MB used, {out[6]} MB available')

    # ------------------------------------------------------------------ steps
    def reset(self, pose=SPAWN):
        subprocess.run(['gz', 'service', '-s', '/world/signpark_lot/set_pose', '--reqtype', 'gz.msgs.Pose',
                        '--reptype', 'gz.msgs.Boolean', '--timeout', '3000', '--req',
                        f'name: "signpark_car", position: {{x: {pose[0]}, y: {pose[1]}, z: 0.05}}, '
                        f'orientation: {{w: 1}}'], capture_output=True)
        # like run_trials: wait until odometry shows the car at the pose and at rest, so the next goal
        # does not start from a stale pose (Gazebo runs below real time here)
        t = time.time()
        while time.time() - t < 30:
            xy = self.node.car_xy
            if xy and math.hypot(xy[0] - pose[0], xy[1] - pose[1]) < 0.1 and self.speed < 0.02:
                break
            time.sleep(0.5)
        time.sleep(1.0)
        self.log('  (car reset to the entrance)' if pose == SPAWN else f'  (car placed at {pose[:2]})')

    def say(self, text, expect=None, stop_after=None):
        """Type one request; wait until it is fully handled. expect: what a correct run does."""
        self.log(f'> {text}' + (f'      [expected: {expect}]' if expect else ''))
        t = time.time()
        self.node.on_command(text)
        msgs = self.drain(1.0)
        if any('Parking with' in m for m in msgs):   # a goal was sent; it is accepted asynchronously
            while self.node.goal_handle is None and time.time() - t < 20:
                msgs += self.drain(0.5)
            if stop_after is not None:
                msgs += self.drain(stop_after)
                self.log('> stop')
                self.node.on_command('stop')
            while self.node.goal_handle is not None and time.time() - t < 900:
                msgs += self.drain(1.0)
            msgs += self.drain(1.5)
            if stop_after is not None:
                time.sleep(2.0)
                self.log(f'  car speed 2 s after stop: {self.speed:.2f} m/s')
        msgs += self.drain(0.5)
        final = msgs[-1] if msgs else ''
        self.results.append(dict(cmd=text, expect=expect or '', final=final, msgs=msgs, s=time.time() - t))
        return msgs

    def scan(self, drive=True, idle_limit=300.0):
        """Scan drive, then wait for the sign readings: until all are read, or no new reading for
        `idle_limit` s (a sign the reader could not classify stays unread; it only retries while the
        board is in view)."""
        if drive:
            self.log('  scan drive down the aisle (sign reader + lidar)...')
            subprocess.run(['ros2', 'run', 'signpark_navigation', 'scan_route'], capture_output=True, timeout=400)
            self.log('  scan drive done; waiting for the sign readings')
        t, last, t_change = time.time(), -1, time.time()
        while time.time() - t < 3600:      # ~70-110 s per sign on this CPU while Gazebo runs
            lot = self.node.lot
            if lot is not None:
                read = [s for s in lot.spots if s.sign_class != 'unknown']
                seen = sum(s.occupancy_known for s in lot.spots)
                if len(read) != last:
                    last, t_change = len(read), time.time()
                    self.log(f'  signs read: {len(read)}/18, spots seen by the lidar: {seen}/18')
                if len(read) == len(lot.spots) or time.time() - t_change > idle_limit:
                    break
            time.sleep(5)
        lot = self.node.lot
        ok = [s.id for s in lot.spots if s.sign_class == self.truth[s.id][0]]
        bad = [f'{s.id}: read {s.sign_class}, true {self.truth[s.id][0]}' for s in lot.spots
               if s.sign_class != self.truth[s.id][0]]
        occ_ok = sum((s.occupancy_known and s.occupied == self.truth[s.id][1]) for s in lot.spots)
        self.log(f'  SIGNS: {len(ok)}/18 read correctly' + (f'; wrong/unread: {bad}' if bad else ''))
        self.log(f'  OCCUPANCY: {occ_ok}/18 correct')
        self.sign_summary = (len(ok), bad, occ_ok)

    def free_model_memory(self, mode='auto'):
        """After the sign reading, on a low-memory machine: stop the sign reader and ask Ollama (its API,
        same as `ollama stop`; works for any install) to unload the VL model. Reading images grows it to
        ~5 GB; on an 8 GB machine Gazebo then swaps until every maneuver times out. The next typed
        request reloads it for text only (~3 GB). mode: auto (only below 12 GB of RAM) | on | off."""
        total_gb = 0.0
        try:
            with open('/proc/meminfo') as f:
                total_gb = int(f.readline().split()[1]) / 1048576
        except Exception:
            pass
        if mode == 'off' or (mode == 'auto' and (total_gb == 0.0 or total_gb >= 12.0)):
            self.log(f'  model kept loaded ({total_gb:.0f} GB RAM; --low-memory {mode})')
            return
        subprocess.run(['pkill', '-INT', '-f', 'lib/signpark_perception/sign_reade' + 'r'])
        model, host = self.node.parser.model, self.node.parser.host
        try:
            body = json.dumps({'model': model, 'keep_alive': 0}).encode()
            urllib.request.urlopen(urllib.request.Request(host + '/api/generate', data=body,
                                   headers={'Content-Type': 'application/json'}), timeout=60).read()
            for _ in range(30):
                loaded = json.load(urllib.request.urlopen(host + '/api/ps', timeout=10)).get('models', [])
                if not any(m.get('name', '').startswith(model) for m in loaded):
                    break
                time.sleep(2)
            self.log(f'  low memory ({total_gb:.1f} GB RAM): sign reader stopped, {model} unloaded')
        except Exception as e:
            self.log(f'  could not unload {model}: {e}')

    def rl_model(self, path):
        subprocess.run(['pkill', '-INT', '-f', 'lib/signpark_learning/rl_nod' + 'e'])
        time.sleep(4)
        subprocess.Popen(['ros2', 'run', 'signpark_learning', 'rl_node', '--ros-args', '-p', f'seed:={self.seed}',
                          '-p', f'model:={path}'], stdout=open(os.path.join(self.out, 'rl_node.log'), 'a'),
                         stderr=subprocess.STDOUT)
        time.sleep(25)
        self.log(f'  rl_node running with {path}')


def parking(d, from_aisle_end=False):
    d.say('park in P09', 'refused: no parking (no driving)')
    d.log('=== 3. Hybrid-A* planner: one per parking type')
    if from_aisle_end:   # where the scan drive ends
        d.reset((41.7, -0.5, 0.0))
    d.say('I want to back in, closest to the entrance', 'P02 back-in, from the end of the aisle (reposition)')
    d.reset()
    d.say('head in somewhere far from the entrance', 'P06 head-in')
    d.reset()
    d.say('parallel park please', 'L01 parallel')
    d.reset()
    d.say('diagonal spot near the entrance', 'A01 angled')
    d.log('=== 4. RL (planner hand-off, her_v3): one per parking type')
    d.reset()
    d.say('back into P05 with the hand-off', 'P05 back-in, rl_handoff')
    d.reset()
    d.say('use the hand-off to park in P04', 'P04 head-in, rl_handoff')
    d.reset()
    d.say('parallel park in L01 using the hand-off', 'L01 parallel, rl_handoff')
    d.reset()
    d.say('an angled spot please, hand-off', 'A01 angled, rl_handoff')
    d.mem()



def summary(d):
    d.log('=== SUMMARY')
    if hasattr(d, 'sign_summary'):
        n, bad, occ = d.sign_summary
        d.log(f'signs read correctly: {n}/18; occupancy correct: {occ}/18')
    for r in d.results:
        d.log(f'{r["cmd"][:50]:50s} | expected: {r["expect"][:45]:45s} | got: {r["final"][:90]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out', default='results/demo_e2e')
    ap.add_argument('--skip-scan', action='store_true',
                    help='the scan drive already happened in this session: only wait for the readings')
    ap.add_argument('--parking-only', action='store_true',
                    help='signs already read in this session (sign reader stopped): run only the parking part')
    ap.add_argument('--keep-alive', default='30m', help='Ollama keep_alive for the parser')
    ap.add_argument('--low-memory', default='auto', choices=['auto', 'on', 'off'],
                    help='unload the VL model after the sign reading (auto: only below 12 GB of RAM)')
    a = ap.parse_args()
    rclpy.init()
    d = Demo(a.seed, a.out, append=a.skip_scan or a.parking_only)
    d.node.parser.keep_alive = a.keep_alive
    time.sleep(3)
    d.drain(2)
    if a.parking_only:
        d.log(f'=== parking only (signs as read earlier; model unloaded between requests: keep_alive={a.keep_alive})')
        lot = d.node.lot
        d.log('  signs in the lot map: ' + ' '.join(f'{s.id}:{s.sign_class}' for s in lot.spots))
        d.mem()
        parking(d, from_aisle_end=True)
        summary(d)
        return
    if not a.skip_scan:
        d.log('=== 1. before the scan: nothing is known yet')
        d.say('which spots are free?', 'no spots: signs unread / spots unseen, drive the aisle first')
        d.say('park anywhere close to me', 'refused: nothing seen yet')
        d.log('=== 2. scan drive: the VLM reads the signs, the lidar marks occupancy')
    else:
        d.log('=== 2 (resumed). waiting for the remaining sign readings')
    d.mem()
    d.scan(drive=not a.skip_scan)
    d.free_model_memory(a.low_memory)
    d.mem()
    d.say('which spots are free?', 'P02 P04 P05 P06 P10 L01 L03 A01 A02')
    parking(d)
    summary(d)
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
