# Image Stitching Panorama

> Combine multiple overlapping photographs into a single panoramic image using Kornia's differentiable stitching pipeline.

## Overview

### What is this?

This workflow takes two or more photographs that share overlapping regions and merges them into one wide-field panoramic image. Under the hood it uses deep-learned feature matching (LoFTR) and robust homography estimation (RANSAC) to align the images before blending them together — all running on GPU-accelerated PyTorch tensors.

### Why use this?

Manually aligning and blending overlapping photos is tedious and error-prone. Traditional stitching tools are not differentiable and cannot be integrated into PyTorch training or research pipelines. This workflow provides a fully differentiable, GPU-accelerated panorama pipeline built on [Kornia](https://github.com/kornia/kornia), making it easy to use in both standalone scripts and larger deep-learning projects.

### When to use this?

Use this workflow when you have multiple images captured from roughly the same position but with different viewing directions and want a single combined panorama.

**Example use cases:**

- Landscape and travel photography panoramas
- Virtual tour and real-estate scene capture
- Satellite and aerial imagery mosaicking
- Scene documentation and surveillance composites
- Research requiring differentiable image registration

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.0+ (with CUDA recommended for reasonable speed)
- A set of overlapping images ordered left-to-right

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-kornia-kornia-image-stitching-panorama.git
cd workflow-kornia-kornia-image-stitching-panorama
pip install -r requirements.txt
```

### Basic Usage

```bash
# Stitch two images into a panorama
python scripts/stitch.py left.jpg right.jpg

# Stitch three images with a custom output path
python scripts/stitch.py img1.jpg img2.jpg img3.jpg --output result/my_panorama.jpg

# Use GPU and save a visualization
python scripts/stitch.py left.jpg right.jpg --device cuda --visualize
```

---

## Project Structure

```
workflow-kornia-kornia-image-stitching-panorama/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default pipeline parameters
├── src/
│   ├── __init__.py
│   ├── io/
│   │   ├── __init__.py
│   │   ├── loader.py           # Image loading and tensor conversion
│   │   └── saver.py            # Panorama saving to disk
│   ├── stitching/
│   │   ├── __init__.py
│   │   ├── matcher.py          # Feature matcher factory (LoFTR)
│   │   └── pipeline.py         # High-level StitchingPipeline class
│   └── utils/
│       ├── __init__.py
│       ├── device.py           # Device selection helpers
│       └── visualization.py    # Matplotlib visualization helpers
├── scripts/
│   ├── stitch.py               # Main CLI entry point
│   └── stitch_demo.py          # Minimal demo showing raw Kornia API
└── tests/
    ├── __init__.py
    └── test_pipeline.py        # Smoke tests for parameter validation
```

**Why this structure?**
This is a computer-vision inference/processing workflow. The code is organised by responsibility: `src/io` handles file I/O, `src/stitching` contains the core pipeline logic and matcher factory, and `src/utils` holds cross-cutting helpers. Entry points in `scripts/` keep the library code importable and testable independently.

---

## Configuration

The pipeline can be configured via CLI flags or the YAML config file at `config/default.yaml`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--images` | Paths to input images (left-to-right order) | *(required)* |
| `--output` | Output file path | `output/panorama.jpg` |
| `--device` | Compute device (`cpu`, `cuda`, `cuda:0`) | Auto-detect |
| `--matcher` | Feature matcher type | `loftr` |
| `--pretrained` | LoFTR weight set (`outdoor`, `indoor`, `indoor_new`) | `outdoor` |
| `--estimator` | Homography estimator (`ransac` or `vanilla`) | `ransac` |
| `--visualize` | Save a matplotlib figure alongside the output | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The stitching pipeline follows five steps:

1. **Load and prepare input images** — Images are read from disk as float32 RGB tensors in [0, 1] range with shape `(1, 3, H, W)`. They must be ordered left-to-right.

2. **Initialise the feature matcher** — LoFTR with pretrained `outdoor` weights finds dense correspondences between overlapping image pairs. The matcher operates on grayscale internally.

3. **Configure ImageStitcher** — The matcher and a homography estimator (`ransac` for robust outlier rejection, or `vanilla` DLT) are wrapped in Kornia's `ImageStitcher` module.

4. **Execute stitching** — Under `torch.inference_mode()`, images are passed through the stitcher which matches features, estimates homographies, warps perspectives, and blends the result sequentially from left to right.

5. **Post-process and save** — Redundant black borders on the right edge are cropped and the result is saved to disk.

### Using the Python API

```python
from src.stitching.pipeline import StitchingPipeline
from src.io.loader import load_images
from src.io.saver import save_panorama

# Create the pipeline (downloads LoFTR weights on first run)
pipeline = StitchingPipeline(device="cuda", estimator="ransac")

# Load images
images = load_images(["left.jpg", "right.jpg"], device="cuda")

# Stitch
panorama = pipeline.stitch(images)

# Save
save_panorama(panorama, "output/panorama.jpg")
```

### Advanced Options

- **Indoor scenes** — Use `--pretrained indoor` for better matching in indoor environments with less texture.
- **Fast mode** — Use `--estimator vanilla` to skip RANSAC and use direct DLT estimation (faster but less robust to outlier matches).
- **Multiple images** — Pass three or more images and they will be stitched sequentially from left to right.

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile scripts/stitch.py
python -m py_compile src/stitching/pipeline.py
```

---

## References

- [Kornia](https://github.com/kornia/kornia) — Differentiable computer vision library for PyTorch
- [Kornia Image Stitching docs](https://kornia.readthedocs.io/en/latest/applications/image_stitching.html)
- [LoFTR: Detector-Free Local Feature Matching with Transformers](https://arxiv.org/abs/2104.00680) — The feature matcher used by default
- [RANSAC (Wikipedia)](https://en.wikipedia.org/wiki/Random_sample_consensus) — The robust estimation method

---

## License

Apache License 2.0 — see [Kornia's license](https://github.com/kornia/kornia/blob/main/LICENSE) for the upstream library.
