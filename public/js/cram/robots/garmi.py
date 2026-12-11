"""GARMI (the lobby's garmi_planar.xml) as CRAM drives it: CRAM's Garmi class (its URDF:
the lobby's joint names). Run in the CRAM kernel after lobby_cram.py."""

ROBOTS["mjcf_assets/robots/aicor/garmi_planar/garmi_planar.xml"] = Robot(
    cls="semantic_digital_twin.robots.garmi.Garmi",
    ctrl={**{f"{s}_fr3_joint{i}": [f"{s}_fr3_joint{i}", 1.0] for s in ("left", "right") for i in range(1, 8)},
          "left_gripper": ["left_fr3_finger_joint1", 255 / 0.04], "right_gripper": ["right_fr3_finger_joint1", 255 / 0.04],
          "head_pan": ["o1_motor_1", 1.0], "head_tilt": ["o1_motor_2", 1.0], "lift": ["lift_0_lower_joint", 1.0]},
    grippers=("left_gripper", "right_gripper"),
    base=("base_x", "base_y", "base_yaw"),
    skip=lambda j: "finger" in j or "wheel" in j,
)
