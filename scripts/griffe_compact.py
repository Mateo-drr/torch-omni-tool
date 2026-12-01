"""
Griffe extension that adapts the project docstrings to the docs, the source is left untouched
The project writes Google style docstrings with no internal blank lines and one sentence per
line, but the griffe Google parser only detects a section header (Args:, Returns:, ...) when a
blank line precedes it, and Markdown joins the sentences into one paragraph. At docs build time
this extension inserts the blank lines, keeps the sentence breaks, and folds the constructor
docstring into the class docstring so class pages read like the PyTorch docs: description,
parameters, then examples.
Registered in mkdocs.yml under the mkdocstrings python handler extensions option.
"""

import ast
import re
from typing import Any

import griffe

_SECTION_NAMES = (
    "Args",
    "Arguments",
    "Params",
    "Parameters",
    "Keyword Args",
    "Keyword Arguments",
    "Other Args",
    "Other Arguments",
    "Other Params",
    "Other Parameters",
    "Returns",
    "Return",
    "Yields",
    "Yield",
    "Receives",
    "Receive",
    "Raises",
    "Raise",
    "Exceptions",
    "Except",
    "Warns",
    "Warnings",
    "Warning",
    "Attributes",
    "Attrs",
    "Functions",
    "Methods",
    "Classes",
    "Modules",
    "Examples",
    "Example",
    "Notes",
    "Note",
    "Deprecated",
)
_SECTION_RE = re.compile(rf"^(?:{'|'.join(_SECTION_NAMES)}):\s*$")
_EXAMPLES_RE = re.compile(r"^Examples?:\s*$")


def add_section_blank_lines(text: str) -> str:
    """
    Insert a blank line before every section header that directly follows text
    Args:
        text (str): Cleaned docstring text
    Returns:
        str: Docstring text with a blank line above each section header
    """
    lines: list[str] = []
    for line in text.splitlines():
        if _SECTION_RE.match(line) and lines and lines[-1].strip():
            lines.append("")
        lines.append(line)
    return "\n".join(lines)


def keep_sentence_breaks(text: str) -> str:
    """
    Keep the line breaks between the sentences of the description, the text before any section
    A line that starts with a capital letter or "(" starts a new sentence and gets a Markdown
    line break before it, other lines continue the line above. Descriptions holding code
    (:: or >>>) are left as they are
    Args:
        text (str): Cleaned docstring text
    Returns:
        str: Docstring text with a hard line break at the end of every description sentence
    """
    lines = text.splitlines()
    end = next((i for i, line in enumerate(lines) if _SECTION_RE.match(line)), len(lines))
    description = lines[:end]
    if any("::" in line or ">>>" in line for line in description):
        return text
    for i in range(len(description) - 1):
        current, following = description[i], description[i + 1]
        if current.strip() and (following[:1].isupper() or following.startswith("(")):
            description[i] = current.rstrip() + "  "
    return "\n".join(description + lines[end:])


def merge_init_docstring(class_text: str, init_text: str) -> str:
    """
    Fold the constructor docstring into the class docstring, PyTorch order
    The summary line of the constructor ("Build a ...") is dropped, its sections go after the
    class description and before the class examples
    Args:
        class_text (str): Docstring text of the class
        init_text (str): Docstring text of __init__
    Returns:
        str: Class description, constructor sections, then the class examples
    """
    class_lines = class_text.splitlines()
    split = next(
        (i for i, line in enumerate(class_lines) if _EXAMPLES_RE.match(line)), len(class_lines)
    )
    init_lines = init_text.splitlines()
    first = next((i for i, line in enumerate(init_lines) if _SECTION_RE.match(line)), None)
    sections = init_lines[first:] if first is not None else []
    merged = [*class_lines[:split], *sections, *class_lines[split:]]
    return add_section_blank_lines("\n".join(merged))


class CompactSections(griffe.Extension):
    """
    Make the compact Google docstrings of the project parseable and PyTorch shaped
    """

    def on_instance(self, *, obj: griffe.Object, **kwargs: Any) -> None:
        """
        Rewrite the docstring of every loaded object before it gets parsed
        Args:
            obj (griffe.Object): Module, class, function or attribute being loaded
            kwargs (Any): Other hook arguments, unused
        """
        if obj.docstring is not None:
            text = keep_sentence_breaks(obj.docstring.value)
            obj.docstring.value = add_section_blank_lines(text)

    def on_class_members(
        self, *, node: ast.AST | griffe.ObjectNode, cls: griffe.Class, **kwargs: Any
    ) -> None:
        """
        Move the constructor docstring into the class docstring once the members are loaded
        Args:
            node (ast.AST | griffe.ObjectNode): Node of the class, unused
            cls (griffe.Class): Class whose members were loaded
            kwargs (Any): Other hook arguments, unused
        """
        init = cls.members.get("__init__")
        if cls.docstring is None or not isinstance(init, griffe.Function) or init.docstring is None:
            return
        cls.docstring.value = merge_init_docstring(cls.docstring.value, init.docstring.value)
        init.docstring = None
