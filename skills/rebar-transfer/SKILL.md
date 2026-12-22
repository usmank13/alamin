---
name: rebar-transfer
description: Transfer a loose crossbar from the stock rack to two supports with a downward-facing gripper and RGB-D camera. Use for sensed rebar placement missions.
---

Inspect the workstation. Record the estimated center and long-axis yaw of the stock, the support midpoint, and the observation confidence. Use the tool frame and units given by the sensor. If one end is obscured, the center may be inferred from the nominal bar length.

Approach above the stock with the jaws open. Align to its measured yaw, descend to grasp near its center, and close. Lift vertically to the requested clearance. Inspect again. Compare the bar height with its first observation and check the jaw encoder. If the bar stayed on the rack, reopen, approach the latest observed center, and retry.

While clear of the supports, align the bar square to them. Compare the observed bar center with the encoder-derived pinch center if a placement correction is needed. Lower gradually, open, retract, then inspect. Report which parts of the placement the camera verifies and any uncertainty due to occlusion.
