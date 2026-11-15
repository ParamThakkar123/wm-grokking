"""Exact block rendering shared by the grid environments.

Each cell is drawn as a solid ``cell_px x cell_px`` block of one palette
colour, so an image decodes back to the grid without loss: read one pixel
per block and match it to the nearest palette colour.
"""

from __future__ import annotations

import numpy as np


def render_grid(grid: np.ndarray, palette: np.ndarray, cell_px: int) -> np.ndarray:
    """``(..., H, W)`` int grid -> ``(..., H*px, W*px, 3)`` uint8 image."""
    grid = np.asarray(grid)
    img = np.asarray(palette, dtype=np.uint8)[grid]  # (..., H, W, 3)
    img = np.repeat(img, cell_px, axis=-3)
    img = np.repeat(img, cell_px, axis=-2)
    return np.ascontiguousarray(img)


def decode_grid(
    image: np.ndarray, palette: np.ndarray, cell_px: int, *, strict: bool = False
) -> np.ndarray:
    """Invert :func:`render_grid`: ``(..., H*px, W*px, 3)`` -> ``(..., H, W)``.

    Samples the centre pixel of every block and returns the index of the
    nearest palette colour. With ``strict=True`` it also checks that every
    block is a single solid palette colour and raises otherwise.
    """
    image = np.asarray(image)
    if image.shape[-3] % cell_px or image.shape[-2] % cell_px:
        raise ValueError(f"Image {image.shape} is not a multiple of cell_px={cell_px}.")
    c = cell_px // 2
    centres = image[..., c::cell_px, c::cell_px, :].astype(np.int32)  # (..., H, W, 3)
    pal = np.asarray(palette, dtype=np.int32)
    dist = ((centres[..., None, :] - pal) ** 2).sum(-1)  # (..., H, W, K)
    grid = dist.argmin(-1).astype(np.uint8)
    if strict and not np.array_equal(render_grid(grid, palette, cell_px), image):
        raise ValueError("Image is not an exact block rendering of any grid.")
    return grid
