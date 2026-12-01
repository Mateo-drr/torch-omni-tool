---
hide:
  - navigation
  - toc
---

<div class="omni-hero" markdown>

<div class="omni-hero__text" markdown>

# torch-omni-tool

A small PyTorch library of reusable network blocks and layers. Every block is a plain
`nn.Module` with type hints and no framework dependencies, so you can import it from here or
copy it into any project.

[Get started](getting-started.md){ .md-button .md-button--primary }
[API reference](api/index.md){ .md-button }

</div>

```bash
pip install torch-omni-tool
```

</div>

[![PyPI](https://img.shields.io/pypi/v/torch-omni-tool?style=flat-square&color=e8590c)](https://pypi.org/project/torch-omni-tool/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License: Non-Commercial](https://img.shields.io/badge/license-Non--Commercial-orange?style=flat-square)](https://github.com/Mateo-drr/torch-omni-tool/blob/main/LICENSE)

## Quick start

```python
import torch
from torch_omni_tool.blocks.ConvNeXtV2 import ConvNeXtBlock

x = torch.randn(2, 64, 56, 56)
y = ConvNeXtBlock(64)(x)  # ConvNeXt V2 block, [2, 64, 56, 56]
```

Import paths mirror the folder tree: every name is imported from the folder that holds it, and
its page in the [API reference](api/index.md) lives at the same path.

## What is inside

<div class="grid cards" markdown>

-   :material-cube-outline:{ .lg .middle } __Blocks__

    ---

    ConvNeXt V1/V2, GRN 1d/2d/3d, RepMoDE 1d/2d/3d, RRDB 2d/3d, Squeeze-and-Excitation and
    ViT positional embeddings.

    [:octicons-arrow-right-24: Reference](api/blocks/index.md)

-   :material-tune-variant:{ .lg .middle } __Normalizations__

    ---

    `LayerNorm2d` for `[b, c, h, w]` and `[b, h, w, c]` inputs.

    [:octicons-arrow-right-24: Reference](api/normalizations/index.md)

-   :material-sine-wave:{ .lg .middle } __Activations__

    ---

    The periodic `Snake` activation with a learnable frequency per channel.

    [:octicons-arrow-right-24: Reference](api/activations/index.md)

-   :material-database-outline:{ .lg .middle } __Datasets__

    ---

    Dataset / DataLoader factory, random local rotation (2d/3d) and CutMix (3d).

    [:octicons-arrow-right-24: Reference](api/datasets/index.md)

-   :material-tools:{ .lg .middle } __Utilities__

    ---

    Timing and metric formatting helpers for training loops.

    [:octicons-arrow-right-24: Reference](api/utils/index.md)

-   :material-book-open-variant:{ .lg .middle } __Guides__

    ---

    [Getting started](getting-started.md), [usage](usage.md),
    [architecture](architecture.md) and the [changelog](changelog.md).

    [:octicons-arrow-right-24: Getting started](getting-started.md)

</div>
