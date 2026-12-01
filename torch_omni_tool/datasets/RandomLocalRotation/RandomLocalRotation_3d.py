# -*- coding: utf-8 -*-
"""
Created on Sun Oct 04 21:15:35 2026
@author: Mateo-drr
"""

import random
from typing import Literal, overload

import torch
from torchvision.transforms import InterpolationMode

from torch_omni_tool.datasets.RandomLocalRotation.RandomLocalRotation_2d import (
    _label_interpolation,
    _radius_bounds,
    _rotate_region,
    _sample_patches,
    _validate_max_rotations,
)


@overload
def random_local_rotation_3d(
    in_tensor: torch.Tensor,
    tlbl: None = None,
    min_radius: int = 16,
    max_radius: int | Literal["image"] = "image",
    center_rotation: bool = True,
    max_rotations: int = 1,
    p: float = 0.5,
) -> torch.Tensor: ...


@overload
def random_local_rotation_3d(
    in_tensor: torch.Tensor,
    tlbl: torch.Tensor,
    min_radius: int = 16,
    max_radius: int | Literal["image"] = "image",
    center_rotation: bool = True,
    max_rotations: int = 1,
    p: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def random_local_rotation_3d(
    in_tensor: torch.Tensor,
    tlbl: torch.Tensor | None = None,
    min_radius: int = 16,
    max_radius: int | Literal["image"] = "image",
    center_rotation: bool = True,
    max_rotations: int = 1,
    p: float = 0.5,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Rotate random circular patches of a chunk, the same circles for every slice, optionally
    together with its label
    Reference: https://www.mdpi.com/2313-433X/9/2/46
    Args:
        in_tensor (torch.Tensor): Input chunk with shape [b, c, h, w]
        tlbl (torch.Tensor | None): Optional label mask with shape [h, w], matching the spatial size
            of the input. When None only the input chunk is augmented
        min_radius (int): Smallest radius of the circular area that gets rotated
        max_radius (int | Literal['image']): Largest radius of the circular area, "image" for the
            largest circle that fits in the image. Drawing that radius rotates the centred
            circle (RCR), smaller radii are placed anywhere they fit (RLR)
        center_rotation (bool): Whether the centred circle (RCR) can be drawn. When False the
            radius stays below the largest one that fits, so only local rotations (RLR) happen
        max_rotations (int): Largest number of non overlapping circular areas rotated. The count
            is drawn uniformly from [1, max_rotations] and each area gets its own radius,
            position and angle. A disk that finds no free spot is skipped
        p (float): Probability of applying the augmentation
    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]: Rotated chunk when tlbl is None, otherwise
            the rotated chunk and rotated label mask
    Examples:
        >>> import torch
        >>> from torch_omni_tool.datasets.RandomLocalRotation import random_local_rotation_3d
        >>> chunk = torch.rand(8, 1, 64, 64)
        >>> label = torch.randint(0, 5, (64, 64))
        >>> chunk, label = random_local_rotation_3d(chunk, label, min_radius=16, p=1.0)
        >>> chunk.shape, label.shape
        (torch.Size([8, 1, 64, 64]), torch.Size([64, 64]))
    """
    _validate_max_rotations(max_rotations)
    if in_tensor.ndim != 4:
        raise ValueError(f"in_tensor must be 4D with shape [b, c, h, w], got {in_tensor.ndim}D")
    h, w = in_tensor.shape[-2:]
    if tlbl is not None and tlbl.shape != (h, w):
        raise ValueError(
            f"tlbl shape {tuple(tlbl.shape)} does not match the input, expected {(h, w)}"
        )
    low, high = _radius_bounds(h, w, min_radius, max_radius, center_rotation)
    if random.random() < p:
        # one set of patches for the whole chunk and its label
        for patch in _sample_patches(h, w, low, high, max_rotations):
            if tlbl is not None:
                _rotate_region(tlbl, patch, _label_interpolation(tlbl))
            _rotate_region(in_tensor, patch, InterpolationMode.BILINEAR)

    if tlbl is None:
        return in_tensor
    return in_tensor, tlbl
