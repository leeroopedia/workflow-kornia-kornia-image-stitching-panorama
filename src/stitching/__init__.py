"""Stitching module: feature matching, homography estimation, and image blending."""

from .matcher import create_matcher
from .pipeline import StitchingPipeline

__all__ = ["create_matcher", "StitchingPipeline"]
