"""Names and helpers for optional IR-node metadata.

Metadata is deliberately non-semantic to the GLAM parser/printer. Backends may
attach facts proven by analysis without growing the core syntax for every new
optimization, in the same spirit as LLVM instruction metadata.
"""

from __future__ import annotations

from typing import Any


STATIC_FILL = "glam.fill.static"


def get_metadata(node: Any, key: str, default: Any = None) -> Any:
    """Return a node metadata value without requiring every node to carry it."""
    return dict(getattr(node, "metadata", ())).get(key, default)
