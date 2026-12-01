"""
Tests for the documentation: the Examples sections of the docstrings run as doctests, and the
generated API reference under docs/api/ matches the package
"""

import doctest
import importlib
import importlib.util
import json
import pkgutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

import torch_omni_tool

ROOT = Path(torch_omni_tool.__file__).parent.parent


def _modules() -> list[ModuleType]:
    """
    Import every module of the package that holds doctest examples
    Returns:
        list[ModuleType]: Modules with at least one example, sorted by name
    """
    found = []
    for info in pkgutil.walk_packages(torch_omni_tool.__path__, "torch_omni_tool."):
        module = importlib.import_module(info.name)
        if any(t.examples for t in doctest.DocTestFinder().find(module)):
            found.append(module)
    return sorted(found, key=lambda m: m.__name__)


@pytest.mark.parametrize("module", _modules(), ids=lambda m: m.__name__)
def test_docstring_examples(module: ModuleType) -> None:
    torch.manual_seed(0)  # the augmentation examples draw random circles
    result = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE, verbose=False)
    assert result.failed == 0, f"{result.failed} of {result.attempted} examples failed"


def test_every_public_class_has_an_example() -> None:
    missing = []
    for info in pkgutil.walk_packages(torch_omni_tool.__path__, "torch_omni_tool."):
        package = importlib.import_module(info.name)
        if not info.ispkg:
            continue
        for name in getattr(package, "__all__", []):
            obj = getattr(package, name)
            if isinstance(obj, type) and ">>>" not in (obj.__doc__ or ""):
                missing.append(f"{package.__name__}.{name}")
    assert missing == []


def test_api_reference_is_up_to_date() -> None:
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_api_docs.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _griffe_compact() -> ModuleType:
    """
    Import the docs build extension, skipping when the docs dependencies are not installed
    Returns:
        ModuleType: The scripts/griffe_compact.py module
    """
    pytest.importorskip("griffe")
    path = ROOT / "scripts" / "griffe_compact.py"
    spec = importlib.util.spec_from_file_location("griffe_compact", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_constructor_sections_go_between_description_and_examples() -> None:
    merged = _griffe_compact().merge_init_docstring(
        "Block summary\nExamples:\n    >>> Block(1)", "Build a block\nArgs:\n    a (int): Width"
    )
    assert merged == "Block summary\n\nArgs:\n    a (int): Width\n\nExamples:\n    >>> Block(1)"


def test_description_sentences_keep_their_line_breaks() -> None:
    text = "First sentence\nSecond sentence that\nwraps\n(1) item\nArgs:\n    a (int): Width"
    expected = (
        "First sentence  \nSecond sentence that\nwraps  \n(1) item\nArgs:\n    a (int): Width"
    )
    assert _griffe_compact().keep_sentence_breaks(text) == expected


def test_descriptions_with_code_are_left_alone() -> None:
    text = "Example::\n\n    Code here"
    assert _griffe_compact().keep_sentence_breaks(text) == text


def test_versioned_docs_layout(tmp_path: Path) -> None:
    for name in ("stable", "dev"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "index.html").write_text(name)
    out = tmp_path / "public"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "assemble_docs_versions.py"),
            str(out),
            f"dev={tmp_path / 'dev'}",
            f"stable={tmp_path / 'stable'}",
        ],
        check=True,
        capture_output=True,
    )
    versions = json.loads((out / "versions.json").read_text())
    assert [v["version"] for v in versions] == ["stable", "dev"]
    assert (out / "stable" / "index.html").read_text() == "stable"
    assert (out / "dev" / "index.html").read_text() == "dev"
    assert 'url=stable/"' in (out / "index.html").read_text()
    assert '["stable", "dev"]' in (out / "404.html").read_text()
