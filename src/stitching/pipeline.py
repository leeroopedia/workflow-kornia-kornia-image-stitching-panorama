"""High-level stitching pipeline that orchestrates the full workflow.

Wraps Kornia's ``ImageStitcher`` with convenience methods for loading,
stitching, and saving panoramas in a single call.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import torch
from torch import nn

from kornia.contrib.image_stitching import ImageStitcher

from .matcher import create_matcher

logger = logging.getLogger(__name__)


class StitchingPipeline:
    """End-to-end panorama stitching pipeline.

    Args:
        matcher_name: Feature matcher to use (default ``"loftr"``).
        pretrained: Pretrained weight set for the matcher.
        estimator: Homography estimation method — ``"ransac"`` (robust) or
            ``"vanilla"`` (plain DLT, faster but less accurate).
        device: Torch device string.  When ``None`` the pipeline selects CUDA
            if available, otherwise CPU.

    Example::

        pipeline = StitchingPipeline(device="cuda")
        panorama = pipeline.stitch(["left.jpg", "right.jpg"])
        pipeline.save(panorama, "panorama.jpg")
    """

    def __init__(
        self,
        matcher_name: str = "loftr",
        pretrained: str = "outdoor",
        estimator: str = "ransac",
        device: Optional[str] = None,
    ) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        logger.info("Initializing stitching pipeline on %s", self.device)

        matcher: nn.Module = create_matcher(name=matcher_name, pretrained=pretrained)
        self.stitcher = ImageStitcher(
            matcher=matcher,
            estimator=estimator,
            blending_method="naive",
        ).to(self.device)

        logger.info(
            "ImageStitcher ready  matcher=%s  estimator=%s",
            matcher_name,
            estimator,
        )

    def stitch(
        self,
        images: List[torch.Tensor],
    ) -> torch.Tensor:
        """Stitch a list of image tensors into a panorama.

        Args:
            images: Ordered list of ``(1, 3, H, W)`` float32 tensors.

        Returns:
            Panorama tensor with shape ``(1, 3, H, W_panorama)``.
        """
        if len(images) < 2:
            raise ValueError("Need at least 2 images to stitch.")

        # Move images to the pipeline device
        imgs = [img.to(self.device) for img in images]

        logger.info("Stitching %d images ...", len(imgs))
        with torch.inference_mode():
            panorama = self.stitcher(*imgs)

        logger.info("Panorama shape: %s", tuple(panorama.shape))
        return panorama

    def stitch_from_paths(
        self,
        image_paths: List[Union[str, Path]],
    ) -> torch.Tensor:
        """Load images from paths and stitch them.

        Convenience wrapper that combines loading and stitching.

        Args:
            image_paths: Ordered list of file paths (left-to-right).

        Returns:
            Panorama tensor.
        """
        from src.io.loader import load_images

        images = load_images(image_paths, device=self.device)
        return self.stitch(images)
