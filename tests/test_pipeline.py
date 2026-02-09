"""Smoke tests for the stitching pipeline modules.

These tests verify that the modules can be imported and that basic
parameter validation works without requiring GPU or pretrained weights.
"""

import pytest
import torch


def test_loader_rejects_single_image(tmp_path):
    """load_images should require at least 2 images."""
    from src.io.loader import load_images

    dummy = tmp_path / "img.jpg"
    dummy.touch()

    with pytest.raises(ValueError, match="At least 2 images"):
        load_images([str(dummy)])


def test_loader_rejects_missing_file():
    """load_images should raise FileNotFoundError for missing files."""
    from src.io.loader import load_images

    with pytest.raises(FileNotFoundError):
        load_images(["/nonexistent/a.jpg", "/nonexistent/b.jpg"])


def test_matcher_factory_rejects_unknown():
    """create_matcher should raise ValueError for unsupported matchers."""
    from src.stitching.matcher import create_matcher

    with pytest.raises(ValueError, match="Unknown matcher"):
        create_matcher(name="not_a_matcher")


def test_matcher_factory_rejects_bad_preset():
    """create_matcher should reject invalid LoFTR presets."""
    from src.stitching.matcher import create_matcher

    with pytest.raises(ValueError, match="Unknown LoFTR preset"):
        create_matcher(name="loftr", pretrained="nonexistent")


def test_device_helper_cpu():
    """get_device should return cpu when explicitly requested."""
    from src.utils.device import get_device

    device = get_device("cpu")
    assert device == torch.device("cpu")


def test_device_helper_auto():
    """get_device(None) should return a valid device without crashing."""
    from src.utils.device import get_device

    device = get_device(None)
    assert isinstance(device, torch.device)
