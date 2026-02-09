"""Panorama result saving utilities."""

import logging
from pathlib import Path
from typing import Union

import torch
import kornia

logger = logging.getLogger(__name__)


def save_panorama(
    panorama: torch.Tensor,
    output_path: Union[str, Path],
) -> Path:
    """Save a panorama tensor to disk as an image file.

    Args:
        panorama: Stitched panorama tensor with shape ``(1, 3, H, W)`` or
            ``(3, H, W)`` in float32 [0, 1] range.
        output_path: Destination file path (e.g. ``"output/panorama.jpg"``).

    Returns:
        The resolved ``Path`` that was written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Remove batch dim if present
    img = panorama.squeeze(0) if panorama.ndim == 4 else panorama

    # Convert to uint8 for saving
    img_uint8 = (img.clamp(0, 1) * 255).byte()

    kornia.io.write_image(str(output_path), img_uint8.cpu())
    logger.info("Saved panorama to %s  shape=%s", output_path, tuple(img_uint8.shape))
    return output_path.resolve()
