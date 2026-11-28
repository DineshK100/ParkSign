"""Compare the 2D sim's lidar with Gazebo's /scan at the same poses (sim-to-Gazebo check).

Start the simulator first (same seed):
    ros2 launch signpark_gazebo sim.launch.py seed:=1 gui:=false rviz:=false
    ros2 run signpark_learning check_lidar --seed 1

The car is teleported to a few poses near the spots; at each pose the real scan is reduced to
the policy's 36 sectors (scan_to_sectors, as the ROS node will do) and compared with the 2D sim.
"""
from __future__ import annotations

import argparse
import math
import os
import subprocess
import time

import numpy as np


def set_pose(x, y, yaw, world='signpark_lot', name='signpark_car'):
    req = (f'name: "{name}", position: {{x: {x}, y: {y}, z: 0.05}}, '
           f'orientation: {{z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}')
    subprocess.run(['gz', 'service', '-s', f'/world/{world}/set_pose', '--reqtype', 'gz.msgs.Pose',
                    '--reptype', 'gz.msgs.Boolean', '--timeout', '3000', '--req', req],
                   check=True, capture_output=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--spots', nargs='*', default=['P04', 'P05', 'L01', 'L03', 'A01', 'A02'])
    a = ap.parse_args(argv)

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from sensor_msgs.msg import LaserScan

    from signpark_gazebo.lot import default_scenario_dir, load_scenario
    from signpark_learning.sim import (ParkingSim, SimConfig, scan_to_sectors,
                                       sector_angles, GEOMETRY_CLASSES)
    from signpark_perception.common import yaw_from_quat

    lot = load_scenario(os.path.join(default_scenario_dir(a.seed), 'scenario.yaml'))
    sim = ParkingSim(SimConfig(randomize=False))
    cfg = sim.cfg

    rclpy.init()
    node = Node('check_lidar')
    last = {}
    node.create_subscription(LaserScan, '/scan', lambda m: last.__setitem__('scan', m), 5)
    node.create_subscription(Odometry, '/odom', lambda m: last.__setitem__('odom', m), 5)

    def wait_fresh(t_after, timeout=10.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            s = last.get('scan')
            if s is not None and s.header.stamp.sec + s.header.stamp.nanosec * 1e-9 > t_after:
                return s
        raise TimeoutError('no /scan - is the simulator running?')

    def odom_at(x, y, timeout=10.0):
        """Wait until odometry shows the car at (x, y); returns (sim time, pose)."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            o = last.get('odom')
            if o is not None:
                p = o.pose.pose
                if math.hypot(p.position.x - x, p.position.y - y) < 0.05:
                    return (o.header.stamp.sec + o.header.stamp.nanosec * 1e-9,
                            (p.position.x, p.position.y, yaw_from_quat(p.orientation)))
        raise TimeoutError('odometry did not reach the teleported pose - is the simulator running?')

    ang = np.degrees(sector_angles(cfg.n_rays))
    errs = []
    for sid in a.spots:
        spot = lot.spot(sid)
        cls = GEOMETRY_CLASSES[spot.geometry][0]
        ep = sim.episode_for(lot, sid, cls)
        sim.ep = ep
        gx, gy, gyaw = ep.goal
        # the goal pose and a pose in the aisle in front of the spot
        poses = [tuple(ep.goal), (spot.cx - 3.0, 0.0, 0.0)]   # in the spot; aisle centre, heading east
        for (x, y, yaw) in poses:
            if sim.collides(x, y, yaw):
                print(f'{sid}: pose ({x:.1f}, {y:.1f}) collides in the 2D sim, skipped')
                continue
            set_pose(x, y, yaw)
            t_now, _ = odom_at(x, y)
            scan = wait_fresh(t_now + 0.3)
            _, gz_pose = odom_at(x, y)
            real = scan_to_sectors(scan.ranges, scan.angle_min, scan.angle_increment, cfg.n_rays, cfg.ray_max,
                                   scan.range_min)
            pred = sim.lidar(*gz_pose, noise=False)
            d = real - pred
            errs.append(d)
            worst = int(np.argmax(np.abs(d)))
            print(f'{sid} pose ({gz_pose[0]:6.2f}, {gz_pose[1]:6.2f}, {math.degrees(gz_pose[2]):6.1f}°): '
                  f'median |err| {np.median(np.abs(d)):.3f} m, max {np.abs(d).max():.2f} m at {ang[worst]:.0f}° '
                  f'(gazebo {real[worst]:.2f}, sim {pred[worst]:.2f}); sectors >0.2 m off: {(np.abs(d) > 0.2).sum()}')
    e = np.abs(np.concatenate(errs))
    print(f'\nall poses: {len(errs)}, median |err| {np.median(e):.3f} m, 95th pct {np.percentile(e, 95):.3f} m, '
          f'sectors >0.2 m off: {(e > 0.2).mean() * 100:.1f}%')
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
