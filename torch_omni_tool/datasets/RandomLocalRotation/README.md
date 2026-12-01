# RandomLocalRotation

Random local rotation (RLR) and random centre rotation (RCR): rotate one or more randomly
placed circular regions of an image, or the largest centred circle, instead of the whole image,
so no empty corners appear. Labels are rotated with the same circles and stay aligned.

| Function | File | Input |
| --- | --- | --- |
| `random_local_rotation_2d` | [`RandomLocalRotation_2d.py`](RandomLocalRotation_2d.py) | `[b, c, h, w]`, optional label `[b, h, w]` |
| `random_local_rotation_3d` | [`RandomLocalRotation_3d.py`](RandomLocalRotation_3d.py) | `[b, c, h, w]`, optional label `[h, w]` |

## Source

- **Paper:** Khaled Alomar, Halil Ibrahim Aysel, Xiaohao Cai, *Data Augmentation in
  Classification and Segmentation: A Survey and New Strategies*, Journal of Imaging 9(2), 46,
  2023 — [doi:10.3390/jimaging9020046](https://doi.org/10.3390/jimaging9020046)
- **Reference code:** the paper does not link any code, both functions are written from its
  description.

## `random_local_rotation_2d`

```python
random_local_rotation_2d(
    in_tensor,
    label=None,
    min_radius=16,
    max_radius="image",
    center_rotation=True,
    max_rotations=1,
    p=0.5,
)
```

Every sample is selected independently with probability `p` and gets its own radius, drawn
uniformly from `[min_radius, max_radius]`, its own position and an angle in `[0, 360)` degrees.
Returns the tensor, or `(tensor, label)` when a label is given.

- `max_radius="image"` is the largest circle that fits, `min(h, w) // 2`. When that radius is
  drawn the circle is placed in the centre of the image (the paper's random centre rotation,
  RCR); any smaller radius is placed anywhere it fits (random local rotation, RLR). With the
  defaults both happen, RCR with probability `1 / (max_radius - min_radius + 1)`. Set
  `min_radius` to the largest radius for RCR only, or `center_rotation=False` for RLR only
  (the largest radius is then left out of the draw).
- `max_rotations` allows several rotated circles per sample. The count is drawn uniformly from
  `[1, max_rotations]`, and each circle gets its own radius, position and angle. Circles never
  overlap: they keep a 2 pixel gap, wider than the anti-aliased rim. A circle that finds no
  free spot after 100 draws is skipped, so a sample can get fewer circles than drawn. That is
  common after an RCR draw, which leaves only the corners free, and it biases later circles
  towards smaller radii when the image is crowded.
- Images are rotated bilinearly. Integer labels are rotated with nearest interpolation and stay
  integer, float labels bilinearly. The disk mask is rotated with the same interpolation as the
  content, so the disk blends into its surroundings over a thin anti-aliased rim (at most
  `sqrt(2)` pixels) and values stay within the input range.
- Any dtype works and is kept. The rotation is computed in float64 for integer and float64
  data, so integer ids up to `2**53` come back unchanged, and in float32 for the other float
  types. CPU and GPU tensors are both supported.
- Raises `ValueError` for a non-4D input, a non-3D label, a label whose shape is not
  `[b, h, w]` of the input, `min_radius < 1`, `min_radius > max_radius`, a `max_radius` larger
  than the image or a string other than `"image"`, or `center_rotation=False` with `min_radius`
  equal to the largest radius.
- Both tensors are modified in place.

```python
import torch
from torch_omni_tool.datasets.RandomLocalRotation import random_local_rotation_2d

images, labels = torch.rand(4, 3, 64, 64), torch.randint(0, 5, (4, 64, 64))
images, labels = random_local_rotation_2d(images, labels, min_radius=16, p=0.5)
```

## `random_local_rotation_3d`

```python
random_local_rotation_3d(
    in_tensor,
    tlbl=None,
    min_radius=16,
    max_radius="image",
    center_rotation=True,
    max_rotations=1,
    p=0.5,
)
```

With probability `p` one set of circles (count, radii, positions and angles) is drawn and
applied to every sample of the chunk and to the label, with the same radius range,
interpolation and validation as the 2D version. The input must be 4D `[b, c, h, w]` and the
label `[h, w]` with the same spatial size. The chunk and label are modified in place.

## Differences from the paper

- The paper treats RLR and RCR as separate augmentations; here RCR is the case where the
  largest radius is drawn, so one call mixes both.
- The paper does not give a radius range, only "a randomly generated centre and radius within
  the image". `min_radius` and `max_radius` make that range explicit; the default
  `min_radius=16` avoids tiny disks where the rotation is mostly interpolation blur.
- The paper rotates one circle per image (Algorithm 1), which is the default
  `max_rotations=1`. Several non overlapping circles per image are an extension.

## Caveats

- `random_local_rotation_3d` rotates in the last two dimensions despite its name: it takes a
  `[b, c, h, w]` chunk of slices and rotates them all with the same in-plane patch, there is no
  3D rotation and a 5D volume is rejected.
