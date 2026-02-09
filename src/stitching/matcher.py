"""Feature matcher factory for the stitching pipeline.

Provides a simple interface to instantiate LoFTR or LocalFeatureMatcher
with sensible defaults for panorama stitching.
"""

import logging
from typing import Optional

from torch import nn

import kornia.feature as KF

logger = logging.getLogger(__name__)

_VALID_MATCHERS = ("loftr",)
_LOFTR_PRESETS = ("outdoor", "indoor", "indoor_new")


def create_matcher(
    name: str = "loftr",
    pretrained: Optional[str] = "outdoor",
) -> nn.Module:
    """Instantiate a feature matching module for use with ImageStitcher.

    Args:
        name: Matcher type.  Currently only ``"loftr"`` is supported.
        pretrained: Pretrained weight set.  For LoFTR, one of
            ``"outdoor"`` (recommended for general scenes),
            ``"indoor"``, or ``"indoor_new"``.

    Returns:
        An ``nn.Module`` that accepts the dict format expected by
        ``ImageStitcher.preprocess``.

    Raises:
        ValueError: If *name* or *pretrained* is not recognised.
    """
    name = name.lower()
    if name not in _VALID_MATCHERS:
        raise ValueError(
            f"Unknown matcher '{name}'. Choose from: {_VALID_MATCHERS}"
        )

    if name == "loftr":
        if pretrained not in _LOFTR_PRESETS:
            raise ValueError(
                f"Unknown LoFTR preset '{pretrained}'. Choose from: {_LOFTR_PRESETS}"
            )
        logger.info("Creating LoFTR matcher with pretrained='%s'", pretrained)
        return KF.LoFTR(pretrained=pretrained)

    # Unreachable but keeps mypy happy
    raise ValueError(f"Unsupported matcher: {name}")
