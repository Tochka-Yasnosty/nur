"""Configuration constants for hemorrhage classifier."""

from pathlib import Path

# Subtype names (order matters - used for indexing in model)
SUBTYPES = ['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural']
NUM_SUBTYPES = len(SUBTYPES)

# Data paths
DATA_ROOT = Path("/data")
RSNA_DIR = DATA_ROOT / "rsna"
RSNA_NPY_DIR = DATA_ROOT / "rsna_npy"
HEMORRHAGE_MANIFEST = RSNA_NPY_DIR / "hemorrhage_manifest.csv"

# Model input shape (matches gatekeeper preprocessing)
INPUT_SHAPE = (4, 128, 256, 256)  # (channels, depth, height, width)
IN_CHANNELS = 4
SPATIAL_DIMS = 3

# 4 clinical windows (from preprocessing/config.py)
WINDOWS = {
    'Brain': {'level': 50, 'width': 140},    # Ch0
    'Blood': {'level': 70, 'width': 60},     # Ch1 (hemorrhage detection)
    'Stroke': {'level': 30, 'width': 40},    # Ch2
    'Bone': {'level': 1600, 'width': 2800},  # Ch3
}

# Training config defaults
DEFAULT_BATCH_SIZE = 8
DEFAULT_NUM_EPOCHS = 100
DEFAULT_LR = 1e-4
DEFAULT_WARMUP_EPOCHS = 5
DEFAULT_SWA_START_EPOCH = 80
DEFAULT_LABEL_SMOOTHING = 0.05

# GradCAM config
GRADCAM_TARGET_LAYER = "backbone._blocks.6.15._project_conv"
GRADCAM_PROB_THRESHOLD = 0.3
GRADCAM_CAM_THRESHOLD_PERCENTILE = 85
GRADCAM_DILATION_ITERATIONS = 2

# Volume estimation config
VOLUME_EST_CAM_THRESHOLD = 0.5
VOLUME_EST_BRAIN_CHANNEL_THRESHOLD = 0.03  # Below this = air/background
