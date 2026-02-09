"""Visualization helpers for panorama results."""

import logging
from pathlib import Path
from typing import Optional, Union

import torch

logger = logging.getLogger(__name__)


def visualize_panorama(
    panorama: torch.Tensor,
    output_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> None:
    """Display and/or save the stitched panorama using matplotlib.

    Args:
        panorama: Panorama tensor ``(1, 3, H, W)`` or ``(3, H, W)`` in
            float32 [0, 1].
        output_path: If provided, save the figure to this path.
        show: If *True*, call ``plt.show()`` (blocks execution).
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning(
            "matplotlib is not installed; skipping visualization. "
            "Install it with: pip install matplotlib"
        )
        return

    import kornia

    img_np = kornia.tensor_to_image(panorama.squeeze(0) if panorama.ndim == 4 else panorama)

    fig, ax = plt.subplots(1, 1, figsize=(18, 6))
    ax.imshow(img_np)
    ax.set_title("Stitched Panorama")
    ax.axis("off")
    fig.tight_layout()

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(output_path), dpi=150, bbox_inches="tight")
        logger.info("Saved visualization to %s", output_path)

    if show:
        plt.show()
    else:
        plt.close(fig)
