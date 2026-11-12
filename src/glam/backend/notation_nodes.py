"""Finch Notation nodes GLAM adds to those of finch.finch_notation."""

from __future__ import annotations

from dataclasses import dataclass

from finch import finch_notation as ntn
from finch.finch_notation.nodes import NotationTree


@dataclass(eq=True, frozen=True)
class Let(NotationTree, ntn.NotationStatement):
    """Notation AST statement that runs body with var bound to val."""

    var: ntn.Variable
    val: ntn.NotationExpression
    body: ntn.NotationStatement

    @property
    def children(self):
        return [self.var, self.val, self.body]
