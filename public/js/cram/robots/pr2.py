"""The PR2 (the lobby's aicor/pr2, converted from the URDF CRAM's PR2 class reads) as CRAM
drives it. Run in the CRAM kernel after lobby_cram.py."""

_PR2_ARM = ("shoulder_pan", "shoulder_lift", "upper_arm_roll", "elbow_flex", "forearm_roll", "wrist_flex", "wrist_roll")

ROBOTS["mjcf_assets/robots/aicor/pr2/pr2.xml"] = Robot(
    cls="semantic_digital_twin.robots.pr2.PR2",
    ctrl={**{f"{s}_{j}": [f"{s}_{j}_joint", 1.0] for s in "rl" for j in _PR2_ARM},
          "r_gripper": ["r_gripper_l_finger_joint", 1.0], "l_gripper": ["l_gripper_l_finger_joint", 1.0],
          "torso_lift": ["torso_lift_joint", 1.0], "head_pan": ["head_pan_joint", 1.0], "head_tilt": ["head_tilt_joint", 1.0]},
    grippers=("r_gripper", "l_gripper"),
    base=("base_x", "base_y", "base_yaw"),
    skip=lambda j: "finger" in j,
)
