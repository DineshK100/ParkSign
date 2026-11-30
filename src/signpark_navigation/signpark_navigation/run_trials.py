"""Batch parking trials (E2 planner accuracy, E3 sign-aware vs. sign-blind).

Before every trial the car is stopped, teleported back to the spawn pose and the script waits
until odometry shows it standing still at the spawn, so trials never overlap or inherit motion.
Every trial is logged by the park server (results_csv of navigation.launch.py).

    ros2 run signpark_navigation run_trials P04 P05 L01 A01 --repeats 3
    ros2 run signpark_navigation run_trials --all-free --include-no-parking --ignore-sign both   # E3
"""
import argparse
import math
import subprocess
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

from signpark_msgs.action import Park
from signpark_msgs.msg import LotState

WORLD = 'signpark_lot'
CAR = 'signpark_car'


class Runner(Node):
    def __init__(self):
        super().__init__('run_trials')
        self.odom = None
        self.spots = {}
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(LotState, '/signpark/lot_state', lambda m: self.spots.update({s.id: s for s in m.spots}),
                                 latched)
        self.cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.client = ActionClient(self, Park, '/signpark/park')

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom = (p.x, p.y, yaw, m.twist.twist.linear.x, m.twist.twist.angular.z)

    def spin_for(self, sec):
        t = time.time() + sec
        while time.time() < t:
            rclpy.spin_once(self, timeout_sec=0.02)

    def reset(self, x, y, yaw, tries=5):
        """Stop, teleport to (x, y, yaw), and wait until odometry confirms the car is at rest there."""
        for _ in range(tries):
            for _ in range(10):
                self.cmd.publish(Twist())
                self.spin_for(0.05)
            req = (f'name: "{CAR}", position: {{x: {x}, y: {y}, z: 0.05}}, '
                   f'orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}')
            subprocess.run(['gz', 'service', '-s', f'/world/{WORLD}/set_pose', '--reqtype', 'gz.msgs.Pose',
                            '--reptype', 'gz.msgs.Boolean', '--timeout', '3000', '--req', req],
                           capture_output=True, timeout=10)
            still_since = None
            t_end = time.time() + 6.0
            while time.time() < t_end:
                self.cmd.publish(Twist())
                self.spin_for(0.05)
                if self.odom is None:
                    continue
                ox, oy, oyaw, v, w = self.odom
                at_spawn = math.hypot(ox - x, oy - y) < 0.05 and abs(math.remainder(oyaw - yaw, 2 * math.pi)) < 0.02
                if at_spawn and abs(v) < 0.01 and abs(w) < 0.01:
                    still_since = still_since or time.time()
                    if time.time() - still_since > 1.0:
                        return True
                else:
                    still_since = None
        return False

    def park(self, spot, method, ignore_sign, timeout):
        goal = Park.Goal(spot_id=spot, method=method, ignore_sign=ignore_sign)
        fut = self.client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut, timeout_sec=10.0)
        gh = fut.result()
        if gh is None or not gh.accepted:
            return None
        rf = gh.get_result_async()
        rclpy.spin_until_future_complete(self, rf, timeout_sec=timeout)
        if not rf.done():
            gh.cancel_goal_async()
            self.spin_for(2.0)
            return None
        return rf.result().result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('spots', nargs='*', help='spot ids (default with --all-free: every free legal spot)')
    ap.add_argument('--all-free', action='store_true', help='every spot that is free and not "no parking"')
    ap.add_argument('--include-no-parking', action='store_true',
                    help='with --all-free also free "no parking" spots (E3: the sign-aware car must refuse them)')
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--method', default='planner', choices=['planner', 'rl', 'rl_handoff'])
    ap.add_argument('--ignore-sign', default='no', choices=['no', 'yes', 'both'],
                    help='"both" runs every trial sign-aware and sign-blind (E3)')
    ap.add_argument('--spawn', type=float, nargs=3, default=[-6.0, -1.5, 0.0], metavar=('X', 'Y', 'YAW'))
    ap.add_argument('--timeout', type=float, default=240.0, help='s per trial')
    a, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Runner()
    if not node.client.wait_for_server(timeout_sec=15.0):
        print('park server not available - is navigation.launch.py running?')
        return
    spots = list(a.spots)
    if a.all_free:
        node.spin_for(3.0)
        if not node.spots:
            print('no /signpark/lot_state - is lot_map running?')
            return
        unseen = [s.id for s in node.spots.values() if not s.occupancy_known]
        if unseen:
            print(f'occupancy unknown (not seen by the lidar yet, skipped): {unseen} - run scan_route first')
        spots += [s.id for s in node.spots.values()
                  if s.occupancy_known and not s.occupied
                  and (a.include_no_parking or s.sign_class != 'no_parking') and s.id not in spots]
    blind = {'no': [False], 'yes': [True], 'both': [False, True]}[a.ignore_sign]
    n_ok = n = 0
    for r in range(a.repeats):
        for sid in spots:
            for ig in blind:
                if not node.reset(*a.spawn):  # also before refusals: keeps every trial identical
                    print('could not reset the car to the spawn pose - stopping')
                    return
                t0 = time.time()
                res = node.park(sid, a.method, ig, a.timeout)
                n += 1
                if res is None:
                    print(f'[{r + 1}/{a.repeats}] {sid} ignore_sign={ig}: no result (rejected or timed out)')
                    continue
                n_ok += res.success
                print(f'[{r + 1}/{a.repeats}] {sid} ignore_sign={ig}: success={res.success} ({res.message}) '
                      f'pos={res.position_error:.2f}m yaw={res.heading_error:.1f}deg '
                      f'dir_changes={res.direction_changes} t={time.time() - t0:.0f}s collision={res.collision}',
                      flush=True)
    print(f'\n{n_ok}/{n} trials succeeded')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
