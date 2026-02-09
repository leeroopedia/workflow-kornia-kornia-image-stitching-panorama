#!/usr/bin/env python3
"""Minimal demo showing the core Kornia API calls for image stitching.

This script demonstrates the raw API usage without the project's wrapper
modules.  It is useful for understanding the underlying Kornia calls.

Usage:
    python scripts/stitch_demo.py left.jpg right.jpg
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", help="Path to the left image.")
    parser.add_argument("right", help="Path to the right image.")
    parser.add_argument("--output", "-o", default="output/demo_panorama.jpg")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    import kornia
    import kornia.feature as KF
    from kornia.contrib.image_stitching import ImageStitcher

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Device: %s", device)

    # Step 1 — Load images as float32 RGB tensors
    img_left = kornia.io.load_image(
        args.left, kornia.io.ImageLoadType.RGB32, device=device
    ).unsqueeze(0)
    img_right = kornia.io.load_image(
        args.right, kornia.io.ImageLoadType.RGB32, device=device
    ).unsqueeze(0)
    logger.info("Left: %s  Right: %s", img_left.shape, img_right.shape)

    # Step 2 — Initialise the LoFTR feature matcher
    matcher = KF.LoFTR(pretrained="outdoor")

    # Step 3 — Configure the ImageStitcher with RANSAC estimation
    stitcher = ImageStitcher(matcher, estimator="ransac").to(device)

    # Step 4 — Execute stitching under inference mode
    with torch.inference_mode():
        panorama = stitcher(img_left, img_right)

    logger.info("Panorama shape: %s", panorama.shape)

    # Step 5 — Save the result
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    img_uint8 = (panorama.squeeze(0).clamp(0, 1) * 255).byte()
    kornia.io.write_image(str(out), img_uint8.cpu())
    logger.info("Saved to %s", out)


if __name__ == "__main__":
    main()
