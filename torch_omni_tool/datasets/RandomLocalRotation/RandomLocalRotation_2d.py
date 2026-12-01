# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 2026
@author: Mateo-drr
"""

import random
from dataclasses import dataclass
from typing import Literal, overload

import torch
import torchvision.transforms.functional as tf
from torchvision.transforms import InterpolationMode


@dataclass
class _Patch:
    """
    Location, angle and mask of a circular region to be rotated. The mask is built on the CPU in
    float32, _rotate_region moves it to the device and dtype of the data
    """

    x: int
    y: int
    diameter: int
    ang: float
    circle: torch.Tensor


def _disk_mask(diameter: int) -> torch.Tensor:
    """
    Build a circular mask inscribed in a square of the given side
    Args:
        diameter (int): Side of the square the circle is inscribed in
    Returns:
        torch.Tensor: Float mask with shape [diameter, diameter], 1 inside the circle and 0 outside
    """
    coords = torch.arange(diameter, dtype=torch.float32) - (diameter - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    radius = (diameter - 1) / 2
    return ((xx**2 + yy**2) <= radius**2).to(torch.float32)


def _radius_bounds(
    h: int,
    w: int,
    min_radius: int,
    max_radius: int | Literal["image"],
    center_rotation: bool,
) -> tuple[int, int]:
    """
    Resolve and validate the range of radii a patch can be drawn from
    Args:
        h (int): Height of the image
        w (int): Width of the image
        min_radius (int): Smallest radius that can be drawn
        max_radius (int | Literal['image']): Largest radius that can be drawn, "image" for the
            largest circle that fits in the image
        center_rotation (bool): Whether the largest radius, the centred circle, can be drawn
    Returns:
        tuple[int, int]: Smallest and largest radius, both inclusive
    """
    if isinstance(max_radius, str) and max_radius != "image":
        raise ValueError(f'max_radius must be an int or "image", got {max_radius!r}')
    largest = min(h, w) // 2
    upper = largest if max_radius == "image" else max_radius
    if min_radius < 1:
        raise ValueError(f"min_radius must be at least 1, got {min_radius}")
    if upper > largest:
        raise ValueError(
            f"max_radius {upper} gives a patch larger than the spatial size ({h}, {w}), "
            f"the largest radius that fits is {largest}"
        )
    if min_radius > upper:
        raise ValueError(f"min_radius {min_radius} is larger than max_radius {upper}")
    if not center_rotation and upper == largest:
        # drawing the largest radius always centres the circle, so leave it out
        upper = largest - 1
        if min_radius > upper:
            raise ValueError(
                f"center_rotation=False leaves no radius to draw: min_radius {min_radius} is the "
                f"largest radius that fits, use a smaller one"
            )
    return min_radius, upper


def _sample_patch(h: int, w: int, min_radius: int, max_radius: int) -> _Patch:
    """
    Draw the radius, location and angle of a circular patch that fits in the image. When the
    radius is the largest that fits, the patch is centred (random centre rotation, RCR)
    Args:
        h (int): Height of the image
        w (int): Width of the image
        min_radius (int): Smallest radius, inclusive
        max_radius (int): Largest radius, inclusive
    Returns:
        _Patch: Patch with a random radius, position and angle
    """
    radius = random.randint(min_radius, max_radius)
    diameter = 2 * radius
    # top corner of the square area that hosts the circle
    if radius == min(h, w) // 2:
        x, y = (h - diameter) // 2, (w - diameter) // 2
    else:
        x = random.randint(0, h - diameter)
        y = random.randint(0, w - diameter)
    ang = random.uniform(0.0, 360.0)
    return _Patch(x=x, y=y, diameter=diameter, ang=ang, circle=_disk_mask(diameter))


# pixels kept free between two disks, wider than the anti-aliased rim (at most sqrt(2) pixels)
# that a bilinear rotation blends around each disk
_DISK_GAP = 2.0
# draws tried for each disk before giving up on it
_MAX_ATTEMPTS = 100


def _disks_overlap(first: _Patch, second: _Patch) -> bool:
    """
    Check whether two circular patches, padded by the gap kept between disks, overlap
    Args:
        first (_Patch): One patch
        second (_Patch): The other patch
    Returns:
        bool: True when the disks are closer than the gap
    """
    r1, r2 = (first.diameter - 1) / 2, (second.diameter - 1) / 2
    dx = (first.x + r1) - (second.x + r2)
    dy = (first.y + r1) - (second.y + r2)
    return bool(dx**2 + dy**2 < (r1 + r2 + _DISK_GAP) ** 2)


def _sample_patches(
    h: int,
    w: int,
    min_radius: int,
    max_radius: int,
    max_rotations: int,
) -> list[_Patch]:
    """
    Draw between 1 and max_rotations circular patches that do not overlap each other
    Args:
        h (int): Height of the image
        w (int): Width of the image
        min_radius (int): Smallest radius, inclusive
        max_radius (int): Largest radius, inclusive
        max_rotations (int): Largest number of patches, the count is drawn uniformly from
            [1, max_rotations]
    Returns:
        list[_Patch]: Non overlapping patches. A disk that finds no free spot after
            _MAX_ATTEMPTS draws is skipped, so the list can be shorter than the drawn count
    """
    count = random.randint(1, max_rotations) if max_rotations > 1 else 1
    patches: list[_Patch] = []
    for _ in range(count):
        for _ in range(_MAX_ATTEMPTS):
            patch = _sample_patch(h, w, min_radius, max_radius)
            if not any(_disks_overlap(patch, other) for other in patches):
                patches.append(patch)
                break
    return patches


def _compute_dtype(dtype: torch.dtype) -> torch.dtype:
    """
    Pick the floating point type the rotation is computed in, precise enough to give back the
    untouched values of the input
    Args:
        dtype (torch.dtype): Data type of the input
    Returns:
        torch.dtype: float64 for integers (float32 is exact only up to 2**24) and float64 inputs,
            float32 otherwise
    """
    if not dtype.is_floating_point:
        return torch.float64
    return torch.promote_types(dtype, torch.float32)


def _rotate_region(
    data: torch.Tensor,
    patch: _Patch,
    interpolation: InterpolationMode,
) -> None:
    """
    Rotate a circular region of a tensor in place, keeping the surrounding ring. The region is
    computed in the dtype picked by _compute_dtype and written back in the dtype of the data
    Args:
        data (torch.Tensor): Tensor whose last two dimensions are spatial, mutated in place
        patch (_Patch): Location, angle and mask of the circular region to rotate
        interpolation (InterpolationMode): Interpolation used while rotating
    """
    box = (
        Ellipsis,
        slice(patch.x, patch.x + patch.diameter),
        slice(patch.y, patch.y + patch.diameter),
    )
    compute_dtype = _compute_dtype(data.dtype)
    region = data[box].to(compute_dtype)
    # the mask is built on the CPU when the patch is drawn, move it next to the data
    circle = patch.circle.to(device=data.device, dtype=compute_dtype)
    # leading dimensions are flattened into channels, rotate only takes up to 4D tensors
    rotated = tf.rotate(
        (region * circle).reshape(-1, patch.diameter, patch.diameter),
        patch.ang,
        interpolation=interpolation,
    ).reshape(region.shape)
    # the mask goes through the same interpolation as the content, so the weights of the rotated
    # disk and of the kept surroundings sum to one on the edge of the disk
    rotated_circle = tf.rotate(circle.unsqueeze(0), patch.ang, interpolation=interpolation).squeeze(
        0
    )
    combined = rotated + region * (1.0 - rotated_circle)
    if not torch.is_floating_point(data):
        combined = combined.round()
    data[box] = combined.to(data.dtype)


def _validate_max_rotations(max_rotations: int) -> None:
    """
    Check that at least one rotation is allowed
    Args:
        max_rotations (int): Largest number of circular areas to rotate
    """
    if max_rotations < 1:
        raise ValueError(f"max_rotations must be at least 1, got {max_rotations}")


def _label_interpolation(label: torch.Tensor | None) -> InterpolationMode:
    """
    Pick the interpolation for a label, nearest for integer labels so they stay valid classes
    Args:
        label (torch.Tensor | None): Label tensor, or None
    Returns:
        InterpolationMode: Nearest for integer or missing labels, bilinear for float labels
    """
    if label is None or not torch.is_floating_point(label):
        return InterpolationMode.NEAREST
    return InterpolationMode.BILINEAR


@overload
def random_local_rotation_2d(
    in_tensor: torch.Tensor,
    label: None = None,
    min_radius: int = 16,
    max_radius: int | Literal["image"] = "image",
    center_rotation: bool = True,
    max_rotations: int = 1,
    p: float = 0.5,
) -> torch.Tensor: ...


@overload
def random_local_rotation_2d(
    in_tensor: torch.Tensor,
    label: torch.Tensor,
    min_radius: int = 16,
    max_radius: int | Literal["image"] = "image",
    center_rotation: bool = True,
    max_rotations: int = 1,
    p: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]: ...


def random_local_rotation_2d(
    in_tensor: torch.Tensor,
    label: torch.Tensor | None = None,
    min_radius: int = 16,
    max_radius: int | Literal["image"] = "image",
    center_rotation: bool = True,
    max_rotations: int = 1,
    p: float = 0.5,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Rotate random circular patches of a batch of 2D images, optionally together with the labels
    Reference: https://www.mdpi.com/2313-433X/9/2/46
    Args:
        in_tensor (torch.Tensor): Batch of images with shape [b, c, h, w]
        label (torch.Tensor | None): Optional batch of label masks with shape [b, h, w], matching
            the batch and spatial size of the input. When None only the input tensor is augmented
        min_radius (int): Smallest radius of the circular area that gets rotated
        max_radius (int | Literal['image']): Largest radius of the circular area, "image" for the
            largest circle that fits in the image. Drawing that radius rotates the centred
            circle (RCR), smaller radii are placed anywhere they fit (RLR)
        center_rotation (bool): Whether the centred circle (RCR) can be drawn. When False the
            radius stays below the largest one that fits, so only local rotations (RLR) happen
        max_rotations (int): Largest number of non overlapping circular areas rotated. The count
            is drawn uniformly from [1, max_rotations] and each area gets its own radius,
            position and angle. A disk that finds no free spot is skipped
        p (float): Probability of applying the augmentation to each sample
    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]: Rotated image batch when label is None,
            otherwise the rotated image batch and label batch
    Examples:
        >>> import torch
        >>> from torch_omni_tool.datasets.RandomLocalRotation import random_local_rotation_2d
        >>> images = torch.rand(4, 3, 64, 64)
        >>> labels = torch.randint(0, 5, (4, 64, 64))
        >>> images, labels = random_local_rotation_2d(images, labels, min_radius=16, p=0.5)
        >>> images.shape, labels.shape
        (torch.Size([4, 3, 64, 64]), torch.Size([4, 64, 64]))
        >>> random_local_rotation_2d(images, max_rotations=3).shape
        torch.Size([4, 3, 64, 64])
    """
    _validate_max_rotations(max_rotations)
    if in_tensor.ndim != 4:
        raise ValueError(f"in_tensor must be 4D with shape [b, c, h, w], got {in_tensor.ndim}D")
    if label is not None and label.ndim != 3:
        raise ValueError(f"label must be 3D with shape [b, h, w], got {label.ndim}D")

    b, _, h, w = in_tensor.shape
    if label is not None and label.shape != (b, h, w):
        raise ValueError(
            f"label shape {tuple(label.shape)} does not match the input, expected {(b, h, w)}"
        )
    low, high = _radius_bounds(h, w, min_radius, max_radius, center_rotation)
    label_interp = _label_interpolation(label)

    for i in range(b):
        if random.random() >= p:
            continue
        for patch in _sample_patches(h, w, low, high, max_rotations):
            if label is not None:
                _rotate_region(label[i], patch, label_interp)
            _rotate_region(in_tensor[i], patch, InterpolationMode.BILINEAR)

    if label is None:
        return in_tensor
    return in_tensor, label
