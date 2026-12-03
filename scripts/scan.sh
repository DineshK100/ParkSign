#!/bin/bash
# Drive down the aisle once so the lidar can see which spots are free.
cd "$(dirname "$0")/.."
source setup.sh >/dev/null 2>&1
ros2 run signpark_navigation scan_route
grep occupancy results/live/lot.log 2>/dev/null | tail -1 | sed 's/.*occupancy/occupancy/'
