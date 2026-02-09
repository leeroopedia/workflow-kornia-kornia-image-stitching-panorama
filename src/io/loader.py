"""Image loading utilities for the stitching pipeline.

Handles loading overlapping images from disk and converting them to the
tensor format expected by Kornia's ImageStitcher.
"""

import logging
from pathlib import Path
from typing import List, Optional, Union

import torch
import kornia

logger = logging.getLogger(__name__)


def load_images(
    image_paths: List[Union[str, Path]],
    device: Optional[Union[str, torch.device]] = None,
) -> List[torch.Tensor]:
    """Load a sequence of images and prepare them for stitching.

    Each image is loaded as a float32 RGB tensor in [0, 1] range with shape
    ``(1, 3, H, W)``.  Heights are left unchanged; the caller is responsible
    for ensuring that all images share the same height for optimal results.

    Args:
        image_paths: Ordered list of paths to the images (left-to-right).
        device: Target device for the tensors (e.g. ``"cuda"`` or ``"cpu"``).
            Defaults to CPU when *None*.

    Returns:
        List of ``torch.Tensor`` images, each shaped ``(1, 3, H, W)``.

    Raises:
        FileNotFoundError: If any of the image paths does not exist.
        ValueError: If fewer than two images are provided.
    """
    if len(image_paths) < 2:
        raise ValueError(
            f"At least 2 images are required for stitching, got {len(image_paths)}."
        )

    device = torch.device(device) if device is not None else torch.device("cpu")
    tensors: List[torch.Tensor] = []

    for path in image_paths:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

        img = kornia.io.load_image(str(path), kornia.io.ImageLoadType.RGB32, device=device)
        # Ensure batch dimension: (3, H, W) -> (1, 3, H, W)
        if img.ndim == 3:
            img = img.unsqueeze(0)

        logger.info("Loaded %s  shape=%s  device=%s", path.name, tuple(img.shape), img.device)
        tensors.append(img)

    return tensors
