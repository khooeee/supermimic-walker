"""Facts about the walker in walker.xml that the rest of the code needs."""

NUM_ACTIONS = 6
STATE_DIM = 18  # distance, height, pitch, 6 joint angles, then how fast each changes
CONTEXT_DIM = 3  # floor grip, torso weight, motor strength
MAX_SPEED = 2.0  # m/s
STAND_HEIGHT = 0.96
STAND_JOINTS = [0.3, -0.6, 0.3] * 2  # hip, knee, ankle: right leg, then left

DT = 0.02  # seconds per control step
SUBSTEPS = 4
