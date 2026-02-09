"""Device selection helpers."""

import logging

import torch

logger = logging.getLogger(__name__)


def get_device(requested: str | None = None) -> torch.device:
    """Resolve the compute device.

    Args:
        requested: Explicit device string (``"cpu"``, ``"cuda"``,
            ``"cuda:0"``, etc.).  When *None*, CUDA is used if available.

    Returns:
        A ``torch.device`` instance.
    """
    if requested is not None:
        device = torch.device(requested)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger.info("Selected device: %s", device)
    return device
