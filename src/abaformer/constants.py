"""Fixed definitions shared by every module (channel layout, class order)."""

# Class order used everywhere in the revision code. Never change it between runs:
# the v1 notebook switched between {JA:0,TT:1,IM:2} and {TT:0,JA:1,IM:2}, which
# mislabelled at least one saved ROC figure.
CLASSES = ["TT", "JA", "IM"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# Kinect upper-body joints present in DREAM (spelling as in the JSON files).
JOINTS = [
    "elbow_left", "elbow_right", "hand_left", "hand_right", "head",
    "sholder_center", "sholder_left", "sholder_right", "wrist_left", "wrist_right",
]

# Column layout of the frame cache: eye(3) | head(3) | skeleton(10 joints x 3)
EYE_COLS = slice(0, 3)
HEAD_COLS = slice(3, 6)
SKEL_COLS = slice(6, 36)
N_CHANNELS = 36
CHANNEL_NAMES = (
    [f"eye_{a}" for a in ("rx", "ry", "rz")]
    + [f"head_{a}" for a in ("rx", "ry", "rz")]
    + [f"{j}_{a}" for j in JOINTS for a in ("x", "y", "z")]
)

# Channel subsets used by the v1 modality experiments (paper Sec. 6).
MODALITY_COLS = {
    "eye": list(range(0, 3)),
    "head": list(range(3, 6)),
    "skel": list(range(6, 36)),
}
