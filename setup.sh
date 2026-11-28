# Source this in every new terminal:  source setup.sh
cd "$(dirname "${BASH_SOURCE[0]}")"
deactivate 2>/dev/null
[ -f .venv/bin/activate ] && source .venv/bin/activate
source /opt/ros/jazzy/setup.bash
[ -f install/setup.bash ] && source install/setup.bash
