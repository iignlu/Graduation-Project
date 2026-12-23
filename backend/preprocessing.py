"""Image preprocessing shared by training and inference.

This is the pipeline the shipped checkpoint was trained with. Training
(training/dr_training.py) imports this file; space/preprocessing.py is a
byte-identical copy, because a Hugging Face Space only receives space/.
tests/test_preprocessing.py fails if the two copies diverge.
"""

import cv2
import numpy as np

IMAGE_SIZE = 256
CROP_TOLERANCE = 7
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)


def crop_dark_border(rgb, tol=CROP_TOLERANCE):
    """Crop the black surround so the retina fills the frame."""
    # The original training code ran COLOR_RGB2GRAY on a BGR image, which swaps
    # the red and blue weights. COLOR_BGR2GRAY on RGB reproduces it exactly.
    mask = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) > tol
    if not mask.any():
        return rgb
    return rgb[np.ix_(mask.any(1), mask.any(0))]


def preprocess(rgb):
    """RGB uint8 image -> cropped, 256x256, CLAHE on each RGB channel."""
    resized = cv2.resize(crop_dark_border(rgb), (IMAGE_SIZE, IMAGE_SIZE))
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return cv2.merge([clahe.apply(channel) for channel in cv2.split(resized)])
