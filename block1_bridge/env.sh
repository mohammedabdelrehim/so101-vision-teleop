# Source this in EVERY terminal used for Block 1 (sim + publisher must match):
#   source block1_bridge/env.sh
cd /home/mohammed/Projects/lerobot || return
source /opt/ros/jazzy/setup.bash
source .lerobot/bin/activate
export ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
unset ROS_LOCALHOST_ONLY
echo "Block 1 env: ROS_DOMAIN_ID=$ROS_DOMAIN_ID discovery=$ROS_AUTOMATIC_DISCOVERY_RANGE venv=$(basename "$VIRTUAL_ENV")"
