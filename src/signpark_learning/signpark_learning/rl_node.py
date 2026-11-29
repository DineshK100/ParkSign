"""RL parking policy node (method B in Gazebo).

    ros2 run signpark_learning rl_node --ros-args -p model:=src/signpark_learning/policies/her_v6/best.zip

Waits for /signpark/rl_command (JSON from park_server):
    {"active": true, "spot_id": "P03", "goal": [x, y, yaw]}    start driving to the goal
    {"active": false}                                          stop
While active it builds the same observation as the 2D training env every 0.1 s of *sim* time
(odometry pose + speed, its own steering state, /scan reduced to the policy's lidar sectors, the
goal), runs the policy and publishes /cmd_vel (Ackermann twist, like the planner's tracker).
When the car meets the training env's success condition (within SimConfig's pos/yaw tolerance and
slower than stop_speed) the node brakes and holds: training episodes *end* there, so the policy never
learned to stand still and keeps rocking back and forth if left in control (first Gazebo test: 3 cm /
1 deg off after the handoff, then 23 direction changes until the timeout).
park_server decides success / failure and logs the trial; this node only drives.
"""
from __future__ import annotations

import json
import math
import os
import threading

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

from signpark_description.car import load_car
from signpark_gazebo.lot import default_scenario_dir, load_scenario
from signpark_learning.sim import (SimConfig, action_to_command, build_observation, scan_to_sectors,
                                   to_spot_frame)
from signpark_navigation.maneuver import heading_error_deg
from signpark_navigation.tracker import to_twist

DEFAULT_MODEL = os.path.join('src', 'signpark_learning', 'policies', 'her_v3', 'final.zip')


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class RLNode(Node):
    def __init__(self):
        # the policy was trained at 0.1 s steps: run on Gazebo's clock (real-time factor ~0.7 here)
        super().__init__('rl_policy', parameter_overrides=[Parameter('use_sim_time', value=True)])
        p = self.declare_parameter
        model_path = os.path.expanduser(p('model', DEFAULT_MODEL).value)
        seed = p('seed', 0).value
        sdir = p('scenario_dir', '').value or default_scenario_dir(seed)
        self.deterministic = p('deterministic', True).value
        self.lot = load_scenario(os.path.join(sdir, 'scenario.yaml'))
        self.cfg = SimConfig(randomize=False)
        self.car = load_car()

        from signpark_learning.evaluation import load_policy
        self.policy = load_policy(model_path)
        self.get_logger().info(f'policy: {model_path}')

        self.lock = threading.Lock()
        self.odom = None
        self.scan = None
        self.task = None            # (spot, goal) while active
        self.cmd_v = 0.0
        self.steer = 0.0
        self.steps = 0
        self.parked = False
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(LaserScan, '/scan', self.on_scan, 5)
        self.create_subscription(String, '/signpark/rl_command', self.on_command, 10)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_timer(self.cfg.dt, self.tick)
        self.get_logger().info('rl policy node ready (/signpark/rl_command)')

    def on_odom(self, m):
        p = m.pose.pose
        self.odom = (p.position.x, p.position.y, yaw_of(p.orientation), m.twist.twist.linear.x)

    def on_scan(self, m):
        self.scan = m

    def on_command(self, m):
        try:
            cmd = json.loads(m.data)
        except json.JSONDecodeError:
            self.get_logger().warn(f'bad rl_command: {m.data!r}')
            return
        with self.lock:
            if not cmd.get('active'):
                if self.task is not None:
                    self.get_logger().info(f'stop after {self.steps} steps')
                self.task = None
                self.publish(0.0, 0.0)
                return
            try:
                spot = self.lot.spot(cmd['spot_id'])
            except KeyError:
                self.get_logger().warn(f'unknown spot {cmd.get("spot_id")}')
                return
            self.task = (spot, tuple(float(v) for v in cmd['goal']))
            self.parked = False
            self.cmd_v = self.odom[3] if self.odom else 0.0
            self.steer = 0.0
            self.steps = 0
            self.get_logger().info(f'parking in {spot.id}: goal {self.task[1]}')

    def observation(self, spot, goal):
        x, y, yaw, v = self.odom
        s = self.scan
        rays = scan_to_sectors(s.ranges, s.angle_min, s.angle_increment, self.cfg.n_rays, self.cfg.ray_max,
                               s.range_min)
        return build_observation(self.cfg, self.car, to_spot_frame(spot, x, y, yaw),
                                 to_spot_frame(spot, *goal), v, self.steer, rays)

    def tick(self):
        with self.lock:
            if self.task is None:
                return
            if self.odom is None or self.scan is None:
                self.get_logger().warn('waiting for /odom and /scan', throttle_duration_sec=2.0)
                return
            x, y, yaw, v = self.odom
            gx, gy, gyaw = self.task[1]
            if self.parked or (math.hypot(x - gx, y - gy) <= self.cfg.pos_tol
                               and heading_error_deg(yaw, gyaw) <= self.cfg.yaw_tol_deg
                               and abs(v) <= self.cfg.stop_speed):
                if not self.parked:
                    self.get_logger().info(f'parked after {self.steps} steps: holding')
                self.parked = True
                self.cmd_v, self.steer = 0.0, 0.0
                self.publish(0.0, 0.0)
                return
            obs = self.observation(*self.task)
            action, _ = self.policy.predict(obs, deterministic=self.deterministic)
            self.cmd_v, self.steer = action_to_command(action, self.cmd_v, self.steer, self.cfg, self.car)
            self.steps += 1
            self.publish(self.cmd_v, self.steer)

    def publish(self, v, steer):
        lin, ang = to_twist(v, steer, self.car.wheelbase)
        t = Twist()
        t.linear.x, t.angular.z = float(lin), float(ang)
        self.cmd_pub.publish(t)


def main():
    rclpy.init()
    node = RLNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
