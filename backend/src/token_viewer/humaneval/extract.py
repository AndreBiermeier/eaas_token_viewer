"""Extract candidate code from saved answer content for grading."""

import ast
import re
from typing import Final

EXTRACTOR_VERSION: Final[str] = "2"
"""The version of these rules: it belongs in your verdict identity."""

_BLOCK: Final[re.Pattern[str]] = re.compile(
    r"^```[ \t]*(?P<language>[A-Za-z0-9_+-]*)[^\n]*\n(?P<code>.*?)```[ \t\r]*$",
    re.MULTILINE | re.DOTALL,
)
"""A code block whose closing backticks may follow code on the same line."""

_PYTHON: Final[frozenset[str]] = frozenset({"python", "py", "python3", ""})
"""The labels that count as Python; a block without a label counts too."""


def extract_code(content: str | None, *, entry_point: str | None = None) -> str | None:
    """Return the code in an answer's content, or None if the rules find none.

    Args:
        content: The answer's content as stored, never its reasoning.
        entry_point: The benchmark function to prefer when several blocks match.
    """
    if content is None or not content.strip():
        return None
    if "```" not in content:
        return content

    blocks = [
        block["code"]
        for block in _BLOCK.finditer(content)
        if block["language"].lower() in _PYTHON
    ]
    if not blocks:
        return None
    if entry_point is not None and len(blocks) > 1:
        for code in blocks:
            if _defines_entry_point(code, entry_point):
                return code
    return blocks[0]


def _defines_entry_point(code: str, entry_point: str) -> bool:
    """Check a block's top-level function definitions without executing it."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == entry_point
        for node in tree.body
    )
