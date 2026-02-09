#!/usr/bin/env python3
"""Stitch overlapping images into a panorama.

Usage:
    python scripts/stitch.py image_left.jpg image_right.jpg
    python scripts/stitch.py img1.jpg img2.jpg img3.jpg --output panorama.jpg
    python scripts/stitch.py img1.jpg img2.jpg --device cuda --estimator ransac
    python scripts/stitch.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.io.loader import load_images
from src.io.saver import save_panorama
from src.stitching.pipeline import StitchingPipeline
from src.utils.visualization import visualize_panorama

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "images",
        nargs="+",
        type=str,
        help="Paths to input images, ordered left-to-right.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output/panorama.jpg",
        help="Output path for the stitched panorama (default: output/panorama.jpg).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Compute device (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--matcher",
        type=str,
        default="loftr",
        choices=["loftr"],
        help="Feature matcher to use (default: loftr).",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default="outdoor",
        choices=["outdoor", "indoor", "indoor_new"],
        help="Pretrained weights for LoFTR (default: outdoor).",
    )
    parser.add_argument(
        "--estimator",
        type=str,
        default="ransac",
        choices=["ransac", "vanilla"],
        help="Homography estimator: 'ransac' (robust) or 'vanilla' (fast DLT).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Save a matplotlib visualization alongside the output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Starting panorama stitching with %d images", len(args.images))

    # 1. Load images
    images = load_images(args.images, device=args.device)

    # 2. Build the stitching pipeline
    pipeline = StitchingPipeline(
        matcher_name=args.matcher,
        pretrained=args.pretrained,
        estimator=args.estimator,
        device=args.device,
    )

    # 3. Run stitching
    panorama = pipeline.stitch(images)

    # 4. Save result
    out_path = save_panorama(panorama, args.output)
    logger.info("Panorama saved to %s", out_path)

    # 5. Optional visualization
    if args.visualize:
        viz_path = Path(args.output).with_suffix(".viz.png")
        visualize_panorama(panorama, output_path=viz_path)
        logger.info("Visualization saved to %s", viz_path)

    logger.info("Done.")


if __name__ == "__main__":
    main()
