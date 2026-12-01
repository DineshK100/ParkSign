#!/bin/bash
# Scan drive: the car drives down the aisle once; the lidar marks every spot free / occupied.
cd "$(dirname "$0")/.."
source setup.sh >/dev/null 2>&1
ros2 run signpark_navigation scan_route
grep occupancy results/live/lot.log 2>/dev/null | tail -1 | sed 's/.*occupancy/occupancy/'
