# Source this on BOTH the laptop and the Jetson when the real arm is in the loop:
#   source block1_bridge/env_net.sh
# Same as env.sh but discovery reaches the other machine (Wi-Fi: multicast can be flaky,
# so both IPs are also listed as static peers).
if [ -d /home/mohammed/.venvs/lerobot ]; then            # Jetson
  cd /home/mohammed/Projects/lerobot || return
  source /opt/ros/jazzy/setup.bash
  source /home/mohammed/.venvs/lerobot/bin/activate
else                                                      # laptop
  cd /home/mohammed/Projects/lerobot || return
  source /opt/ros/jazzy/setup.bash
  source .lerobot/bin/activate
fi
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID_OVERRIDE:-42}
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
export ROS_STATIC_PEERS="192.168.1.19;192.168.1.16"
unset ROS_LOCALHOST_ONLY
echo "Block 1 NET env on $(hostname): ROS_DOMAIN_ID=$ROS_DOMAIN_ID discovery=$ROS_AUTOMATIC_DISCOVERY_RANGE peers=$ROS_STATIC_PEERS"
