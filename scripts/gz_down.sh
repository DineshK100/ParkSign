#!/bin/bash
# Stop everything Gazebo / ROS from a SignPark session.
# The [x] in each pattern stops pgrep from matching this script itself.
pats='ros2 launch signpark_gazeb[o]|ros2 launch signpark_navigatio[n]|gz si[m]|parameter_bridg[e]|static_transform_publishe[r]|lib/signpark_perception/lot_ma[p]|lib/signpark_perception/sign_reade[r]|lib/signpark_learning/rl_nod[e]|lib/signpark_navigation/park_serve[r]|planner_serve[r]|map_serve[r]|lifecycle_manage[r]|lib/signpark_navigation/scan_rout[e]|lib/signpark_interaction/cha[t]|scripts/demo_e2[e].py|scripts/chat_smok[e].py'
pids=$(pgrep -f "$pats"); [ -n "$pids" ] && kill -INT $pids 2>/dev/null; sleep 6
pids=$(pgrep -f "$pats"); [ -n "$pids" ] && kill -9 $pids 2>/dev/null; sleep 1
echo "remaining: $(pgrep -fc "$pats")"
