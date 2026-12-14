"""Bit-plane slicing and MSB bit-plane compression (Lecture 7)."""
from __future__ import annotations

import numpy as np


def plane(img: np.ndarray, k: int) -> np.ndarray:
    """Bit plane k (0 = least significant, 7 = most significant) as 0/1."""
    v = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    return (v >> k) & 1


def reconstruct(img: np.ndarray, planes) -> np.ndarray:
    """Rebuild an image from a chosen subset of its bit planes."""
    v = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    mask = sum(1 << k for k in planes)
    return (v & np.uint8(mask)).astype(np.float32)


def msb_compress(img: np.ndarray) -> tuple[list[int], tuple[int, ...]]:
    """Lossy compression keeping only the MSB of each value.

    Steps from the notes: binary of each value -> take the MSB -> lay the
    MSBs out 8 per row, zero-padding the last row -> each row of 8 bits
    becomes one decimal byte.
    """
    msb = plane(img, 7).ravel()
    padded = np.concatenate([msb, np.zeros((-len(msb)) % 8, dtype=np.uint8)])
    rows = padded.reshape(-1, 8)
    codes = [int("".join(map(str, r)), 2) for r in rows]
    return codes, tuple(np.shape(img))


def msb_decompress(codes: list[int], shape: tuple[int, ...]) -> np.ndarray:
    """Decimal -> binary rows -> drop padding -> reshape -> MSB * 128."""
    bits = [int(b) for c in codes for b in format(c, "08b")]
    n = int(np.prod(shape))
    return (np.array(bits[:n], dtype=np.float32) * 128).reshape(shape)
