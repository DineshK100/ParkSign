#!/bin/bash
# Put the car back at the entrance (the start of every parking clip).
cd "$(dirname "$0")/.."
source setup.sh >/dev/null 2>&1
gz service -s /world/signpark_lot/set_pose --reqtype gz.msgs.Pose --reptype gz.msgs.Boolean --timeout 3000 \
  --req 'name: "signpark_car", position: {x: -6, y: -1.5, z: 0.05}, orientation: {w: 1}' > /dev/null \
  && echo "car at the entrance" || echo "reset failed: is the simulator running?"
