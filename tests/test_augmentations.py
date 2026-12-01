"""
Tests for the local rotation augmentations in ``torch_omni_tool.datasets.RandomLocalRotation``.
"""

import random
from collections.abc import Callable
from typing import Any, NamedTuple

import pytest
import torch
from torch.testing import assert_close

from torch_omni_tool.datasets.RandomLocalRotation import (
    random_local_rotation_2d,
    random_local_rotation_3d,
)
from torch_omni_tool.datasets.RandomLocalRotation.RandomLocalRotation_2d import (
    _disks_overlap,
    _Patch,
    _radius_bounds,
    _sample_patch,
    _sample_patches,
)

BATCH, CHANNELS, SIZE, RADIUS = 3, 2, 32, 8


def _images(
    batch: int = BATCH,
    channels: int = CHANNELS,
    size: int = SIZE,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Build a reproducible batch of images
    Args:
        batch (int): Batch size
        channels (int): Number of channels
        size (int): Height and width
        seed (int): Seed of the generator
        dtype (torch.dtype): Data type
    Returns:
        torch.Tensor: Uniform random images with shape [batch, channels, size, size]
    """
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(batch, channels, size, size, generator=generator, dtype=dtype)


class _Variant(NamedTuple):
    """
    How to call and feed one of the rotation functions
    """

    rotate: Callable[..., Any]
    make_input: Callable[..., torch.Tensor]
    label_shape: tuple[int, ...]
    plane: Callable[[torch.Tensor], torch.Tensor]


VARIANTS = [
    _Variant(random_local_rotation_2d, _images, (BATCH, SIZE, SIZE), lambda x: x[:, 0]),
    _Variant(
        random_local_rotation_3d,
        lambda seed=0, dtype=torch.float32: _images(1, 1, seed=seed, dtype=dtype),
        (SIZE, SIZE),
        lambda x: x[0, 0],
    ),
]
IDS = ["2d", "3d"]


def _int_label(variant: _Variant) -> torch.Tensor:
    """
    Build a random integer label for a variant
    Args:
        variant (_Variant): Rotation variant
    Returns:
        torch.Tensor: Integer label in [0, 4)
    """
    return torch.randint(0, 4, variant.label_shape, generator=torch.Generator().manual_seed(9))


# shared behaviour of the 2d and 3d versions


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_no_label_returns_a_tensor(variant: _Variant) -> None:
    x = variant.make_input()
    out = variant.rotate(x.clone(), p=1.0)
    assert isinstance(out, torch.Tensor)
    assert out.shape == x.shape


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_with_label_returns_a_tuple(variant: _Variant) -> None:
    x, label = variant.make_input(), _int_label(variant)
    out, lbl = variant.rotate(x, label, p=1.0)
    assert out.shape == x.shape
    assert lbl.shape == label.shape


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_default_label_is_none(variant: _Variant) -> None:
    x = variant.make_input()
    random.seed(0)
    default = variant.rotate(x.clone(), p=1.0)
    random.seed(0)
    explicit = variant.rotate(x.clone(), None, p=1.0)
    assert_close(default, explicit)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_label_does_not_change_the_input_rotation(variant: _Variant) -> None:
    # rotating a label consumes no randomness, so the input is augmented identically
    x = variant.make_input()
    random.seed(1)
    without = variant.rotate(x.clone(), p=1.0)
    random.seed(1)
    with_label, _ = variant.rotate(x.clone(), _int_label(variant), p=1.0)
    assert_close(without, with_label)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_modifies_the_input_in_place(variant: _Variant) -> None:
    x = variant.make_input()
    assert variant.rotate(x, p=1.0) is x


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_p_zero_is_a_noop(variant: _Variant) -> None:
    x = variant.make_input()
    label = torch.rand(variant.label_shape)
    before_x, before_label = x.clone(), label.clone()
    out, lbl = variant.rotate(x, label, min_radius=RADIUS, p=0.0)
    assert_close(out, before_x, rtol=0, atol=0)
    assert_close(lbl, before_label, rtol=0, atol=0)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_p_one_changes_the_input(variant: _Variant) -> None:
    x = variant.make_input(seed=7)
    assert not torch.equal(variant.rotate(x.clone(), min_radius=RADIUS, p=1.0), x)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_float_label_rotates_together_with_the_input(variant: _Variant) -> None:
    # a float label equal to one input plane is rotated with the same mask and angle
    x = variant.make_input(seed=3)
    label = variant.plane(x).clone()
    out, lbl = variant.rotate(x, label, min_radius=RADIUS, p=1.0)
    assert_close(variant.plane(out), lbl)


@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.uint8, torch.int64],
)
@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_input_dtype_is_preserved(variant: _Variant, dtype: torch.dtype) -> None:
    x = (variant.make_input() * 200).to(dtype)
    out = variant.rotate(x.clone(), min_radius=RADIUS, p=1.0)
    assert out.dtype == dtype
    assert not torch.equal(out, x)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_large_integer_label_ids_are_kept(variant: _Variant) -> None:
    # regression: the rotation ran in float32, exact only up to 2**24, so int64 instance ids
    # above it were rewritten to neighbouring ids
    base = 2**25 + 1
    label = _int_label(variant).to(torch.int64) * 2 + base
    for seed in range(10):
        random.seed(seed)
        _, lbl = variant.rotate(variant.make_input(), label.clone(), min_radius=4, p=1.0)
        assert set(lbl.unique().tolist()) <= {base, base + 2, base + 4, base + 6}


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_constant_input_stays_constant(variant: _Variant) -> None:
    # regression: the mask was rotated with nearest and the content bilinearly, so pixels on the
    # edge of the disk were counted twice (up to ~1.7) or dropped (down to ~0.3)
    x = torch.ones_like(variant.make_input())
    for seed in range(10):
        random.seed(seed)
        out = variant.rotate(x.clone(), min_radius=4, p=1.0)
        assert_close(out, x)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_output_stays_in_the_input_range(variant: _Variant) -> None:
    # regression: edge pixels of the rotated disk could go above the input maximum
    for seed in range(10):
        random.seed(seed)
        x = variant.make_input(seed=seed)
        out = variant.rotate(x.clone(), min_radius=4, p=1.0)
        assert out.min() >= x.min() - 1e-6
        assert out.max() <= x.max() + 1e-6


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_integer_label_keeps_its_classes(variant: _Variant) -> None:
    # regression: an integer label rotated with nearest must be blended with a nearest-rotated
    # mask, a bilinear mask gives in-between values that round to classes not in the label
    label = _int_label(variant) * 4
    for seed in range(10):
        random.seed(seed)
        _, lbl = variant.rotate(variant.make_input(), label.clone(), min_radius=4, p=1.0)
        assert set(lbl.unique().tolist()) <= {0, 4, 8, 12}


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_patch_never_exceeds_max_radius(variant: _Variant) -> None:
    max_radius = 4
    for seed in range(10):
        random.seed(seed)
        x = variant.make_input(seed=seed)
        out = variant.rotate(x.clone(), min_radius=2, max_radius=max_radius, p=1.0)
        changed = (variant.plane(out) != variant.plane(x)).reshape(-1, SIZE, SIZE)
        for sample in changed:
            rows, cols = torch.nonzero(sample, as_tuple=True)
            assert rows.max() - rows.min() < 2 * max_radius
            assert cols.max() - cols.min() < 2 * max_radius


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_image_max_radius_keeps_the_corners(variant: _Variant, dtype: torch.dtype) -> None:
    # min_radius = max_radius = "image" size is the centred circle, the corners are untouched
    # apart from the anti-aliased rim, at most sqrt(2) pixels wide, that bilinear blends in
    # regression: float64 corners were rounded to float32 precision
    x = variant.make_input(seed=2, dtype=dtype)
    random.seed(0)
    out = variant.plane(variant.rotate(x.clone(), min_radius=SIZE // 2, p=1.0))
    coords = torch.arange(SIZE, dtype=torch.float32) - (SIZE - 1) / 2
    distance = (coords[:, None] ** 2 + coords[None, :] ** 2).sqrt()
    corners = distance > (SIZE - 1) / 2 + 1.5
    assert_close(out[..., corners], variant.plane(x)[..., corners], rtol=0, atol=0)


def test_image_max_radius_is_the_largest_circle_that_fits() -> None:
    assert _radius_bounds(32, 48, 3, "image", True) == (3, 16)
    assert _radius_bounds(33, 33, 3, "image", True) == (3, 16)
    assert _radius_bounds(32, 32, 3, 10, True) == (3, 10)


def test_disabling_center_rotation_excludes_the_largest_radius() -> None:
    assert _radius_bounds(32, 48, 3, "image", False) == (3, 15)
    assert _radius_bounds(32, 48, 3, 16, False) == (3, 15)
    assert _radius_bounds(32, 48, 3, 10, False) == (3, 10)
    with pytest.raises(ValueError):
        _radius_bounds(32, 48, 16, "image", False)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_center_rotation_false_never_rotates_the_centred_circle(variant: _Variant) -> None:
    # with min_radius one below the largest, the only other option is the centred circle
    x = variant.make_input()
    for seed in range(20):
        random.seed(seed)
        out = variant.plane(
            variant.rotate(x.clone(), min_radius=SIZE // 2 - 1, center_rotation=False, p=1.0)
        )
        changed = (out != variant.plane(x)).reshape(-1, SIZE, SIZE)
        for sample in changed:
            rows, cols = torch.nonzero(sample, as_tuple=True)
            assert rows.max() - rows.min() < SIZE - 2
            assert cols.max() - cols.min() < SIZE - 2


def test_sampled_patch_respects_the_radius_range_and_fits() -> None:
    random.seed(0)
    diameters = set()
    for _ in range(200):
        patch = _sample_patch(20, 30, 3, 6)
        diameters.add(patch.diameter)
        assert 0 <= patch.x <= 20 - patch.diameter
        assert 0 <= patch.y <= 30 - patch.diameter
    assert diameters == {6, 8, 10, 12}


@pytest.mark.parametrize(("h", "w"), [(20, 30), (30, 20), (21, 21), (32, 32)])
def test_largest_radius_is_centred(h: int, w: int) -> None:
    # drawing the largest radius that fits is the paper's RCR: the circle sits in the centre
    random.seed(0)
    centred = 0
    for _ in range(100):
        patch = _sample_patch(h, w, 3, min(h, w) // 2)
        if patch.diameter == 2 * (min(h, w) // 2):
            assert (patch.x, patch.y) == ((h - patch.diameter) // 2, (w - patch.diameter) // 2)
            centred += 1
    assert 0 < centred < 100


@pytest.mark.parametrize(("h", "w", "low", "high"), [(64, 64, 4, 32), (40, 90, 3, 12)])
def test_sampled_patches_never_overlap(h: int, w: int, low: int, high: int) -> None:
    # includes the largest radius, so a centred RCR disk leaves only the corners free
    for seed in range(50):
        random.seed(seed)
        patches = _sample_patches(h, w, low, high, 6)
        assert 1 <= len(patches) <= 6
        for i, first in enumerate(patches):
            for second in patches[i + 1 :]:
                assert not _disks_overlap(first, second)


def test_disks_overlap_keeps_a_gap() -> None:
    random.seed(0)
    a = _sample_patch(64, 64, 4, 4)
    touching = _Patch(a.x, a.y + a.diameter, a.diameter, 0.0, a.circle)
    far = _Patch(a.x, a.y + a.diameter + 3, a.diameter, 0.0, a.circle)
    assert _disks_overlap(a, a)
    # side by side squares: the disks are 1 pixel apart, closer than the gap
    assert _disks_overlap(a, touching)
    assert not _disks_overlap(a, far)


def test_number_of_patches_is_drawn_between_one_and_max() -> None:
    # small disks on a large image always find room, so the count is the drawn one
    counts = set()
    for seed in range(100):
        random.seed(seed)
        counts.add(len(_sample_patches(128, 128, 3, 4, 4)))
    assert counts == {1, 2, 3, 4}


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_max_rotations_one_is_the_default(variant: _Variant) -> None:
    x = variant.make_input()
    random.seed(6)
    default = variant.rotate(x.clone(), min_radius=4, p=1.0)
    random.seed(6)
    explicit = variant.rotate(x.clone(), min_radius=4, max_rotations=1, p=1.0)
    assert_close(default, explicit, rtol=0, atol=0)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_multiple_rotations_keep_values_and_classes(variant: _Variant) -> None:
    ones = torch.ones_like(variant.make_input())
    label = _int_label(variant) * 4
    for seed in range(10):
        random.seed(seed)
        out, lbl = variant.rotate(
            ones.clone(), label.clone(), min_radius=3, max_radius=6, max_rotations=5, p=1.0
        )
        assert_close(out, ones)
        assert set(lbl.unique().tolist()) <= {0, 4, 8, 12}


def test_3d_rejects_zero_rotations() -> None:
    with pytest.raises(ValueError):
        random_local_rotation_3d(_images(1, 1), min_radius=4, max_rotations=0)


# 2d only: batched labels, per-sample draws and validation


def test_2d_integer_label_stays_integer_and_in_range() -> None:
    labels = torch.randint(0, 5, (BATCH, SIZE, SIZE))
    _, lbl = random_local_rotation_2d(_images(), labels.clone(), min_radius=RADIUS, p=1.0)
    assert lbl.dtype == labels.dtype
    assert lbl.min() >= labels.min()
    assert lbl.max() <= labels.max()


def test_2d_float_label_dtype_is_preserved() -> None:
    labels = torch.rand(BATCH, SIZE, SIZE, dtype=torch.float64)
    _, lbl = random_local_rotation_2d(_images(), labels, min_radius=RADIUS, p=1.0)
    assert lbl.dtype == torch.float64


def test_2d_augments_every_sample_at_p_one() -> None:
    images = _images(batch=4, seed=5)
    out = random_local_rotation_2d(images.clone(), min_radius=RADIUS, p=1.0)
    assert all(not torch.equal(out[i], images[i]) for i in range(4))


@pytest.mark.parametrize(
    ("images", "label", "radii"),
    [
        (torch.rand(BATCH, SIZE, SIZE), None, {}),
        (_images(), torch.rand(BATCH, CHANNELS, SIZE, SIZE), {}),
        (_images(size=16), None, {"min_radius": 4, "max_radius": 9}),
        (_images(size=16), None, {"min_radius": 9}),
        (_images(), None, {"min_radius": 6, "max_radius": 5}),
        (_images(), None, {"min_radius": 0}),
        (_images(), None, {"min_radius": 4, "max_rotations": 0}),
        (_images(), torch.rand(BATCH, SIZE, SIZE + 1), {}),
        (_images(), torch.rand(BATCH + 1, SIZE, SIZE), {}),
    ],
    ids=[
        "3d-input",
        "4d-label",
        "max-radius-too-large",
        "min-radius-too-large",
        "min-above-max",
        "zero-radius",
        "zero-rotations",
        "label-size-mismatch",
        "label-batch-mismatch",
    ],
)
def test_2d_rejects_invalid_inputs(
    images: torch.Tensor, label: torch.Tensor | None, radii: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        random_local_rotation_2d(images, label, p=1.0, **radii)


# 3d only: one patch for the whole chunk


def test_3d_rotates_every_sample_with_the_same_patch() -> None:
    chunk = _images(1, 1).expand(3, 1, SIZE, SIZE).clone()
    out = random_local_rotation_3d(chunk, min_radius=RADIUS, p=1.0)
    assert_close(out[1], out[0], rtol=0, atol=0)
    assert_close(out[2], out[0], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("chunk", "label"),
    [
        (torch.rand(1, 1, 4, SIZE, SIZE), None),
        (torch.rand(SIZE, SIZE), None),
        (_images(1, 1), torch.rand(1, SIZE, SIZE)),
        (_images(1, 1), torch.rand(SIZE, SIZE + 1)),
    ],
    ids=["5d-input", "2d-input", "3d-label", "label-size-mismatch"],
)
def test_3d_rejects_invalid_shapes(chunk: torch.Tensor, label: torch.Tensor | None) -> None:
    # regression: a label shaped like the volume failed with an unpack error, and the spatial
    # size was read from the label without checking it against the input
    with pytest.raises(ValueError):
        random_local_rotation_3d(chunk, label, min_radius=4, p=1.0)


def test_3d_accepts_several_channels() -> None:
    chunk = _images(2, 3)
    out, lbl = random_local_rotation_3d(
        chunk.clone(), torch.rand(SIZE, SIZE), min_radius=RADIUS, p=1.0
    )
    assert out.shape == chunk.shape
    assert lbl.shape == (SIZE, SIZE)


@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
@pytest.mark.parametrize("max_radius", ["Image", "img", ""])
def test_unknown_max_radius_string_is_rejected(variant: _Variant, max_radius: str) -> None:
    # regression: a typo in max_radius raised a TypeError from comparing a str with an int
    with pytest.raises(ValueError, match="max_radius"):
        variant.rotate(variant.make_input(), max_radius=max_radius, p=1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("variant", VARIANTS, ids=IDS)
def test_runs_on_gpu_tensors(variant: _Variant) -> None:
    # regression: the disk mask was built on the CPU and mixed with GPU data
    x = variant.make_input().cuda()
    label = _int_label(variant).cuda()
    out, lbl = variant.rotate(x.clone(), label.clone(), min_radius=4, p=1.0)
    assert out.device == x.device
    assert lbl.device == label.device
    assert not torch.equal(out, x)
