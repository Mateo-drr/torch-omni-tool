# Getting Started

## Installation

Install the latest release from PyPI:

```bash
pip install torch-omni-tool
```

To work on the library, clone the repository and install it in editable mode with the
development tools, and the docs toolchain if you build these pages:

```bash
git clone https://github.com/Mateo-drr/torch-omni-tool.git
cd torch-omni-tool
pip install -e ".[dev,docs]"
```

Requires Python >= 3.12.

## Quick Verification

Import a block and run a forward pass:

```python
import torch
from torch_omni_tool.blocks.ConvNeXtV2 import GRN2d

x = torch.randn(2, 64, 56, 56)
y = GRN2d(64)(x)
print(y.shape)  # torch.Size([2, 64, 56, 56])
```

The subpackages are also reachable off the root package, so with
`import torch_omni_tool as omni` the same layer is `omni.blocks.ConvNeXtV2.GRN2d(64)`.

## Development Tools

```bash
pytest                                  # run the tests
mypy                                    # type check (strict, over torch_omni_tool/ and tests/)
black torch_omni_tool tests scripts     # format (line length 100)
pylint torch_omni_tool                  # lint
python scripts/gen_api_docs.py          # regenerate the API reference pages
zensical serve                          # preview these docs
```

CI runs black, a line length check, pylint (not blocking yet), mypy and pytest on every push.
The API reference under `docs/api/` is generated from the package by
`scripts/gen_api_docs.py`, and `pytest` fails when it is out of date.

See [`CONTRIBUTING.md`](https://github.com/Mateo-drr/torch-omni-tool/blob/main/CONTRIBUTING.md)
for the code conventions.
