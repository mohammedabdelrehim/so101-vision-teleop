# SO101 Vision Teleop & Bimanual Pipeline

## Environment & Paths
- Laptop repo root: `/home/mohammed/Projects/lerobot`
- Teleop repo (local + upstream): `SO101_Human_Teleop/` (`https://github.com/henrynitzberg/SO101_Human_Teleop`)
- Laptop venv: `source .lerobot/bin/activate`
- Robot MuJoCo/XML model: `SO101/so101_new_calib.xml`
- Laptop has ROS 2 and MuJoCo; Jetson Orin Nano has `/home/mohammed/Projects/lerobot`, `~/.venvs/lerobot/bin/activate`, `arm_calibration/`, `/dev/ttyACM0`, `/dev/ttyACM1`, GXIVISION-LS1M02 (USB), Pi HQ camera (CSI), and ROS 2 over Wi-Fi SSH or Ethernet.

## Workflow & Safety Rules
- Active milestone: Block 1 only (laptop camera + phone vision input -> ROS 2 -> MuJoCo dual SO-101 view). Do not move to Jetson or live motor commands until the user explicitly approves.
- Design command schemas for two arms (left hand -> one arm, right hand -> other arm) with clear units, bounds, and hold/neutral behavior.
- State a short plan before editing, run a non-destructive check or dry run when possible, and stop after giving manual verification steps so the user can approve the block.
