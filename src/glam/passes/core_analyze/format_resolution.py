"""Find the format of each tensor of a Glam IR function.

The program declares the format of each tensor argument and each tensor it
creates after the function, and passes record the formats of the tensors they
add, so each tensor has a single format. Scalars are left to
ScalarFormatAnalysis.
"""

from __future__ import annotations

from finch.algebra import TensorFType

from ...ir.core_nodes import Alias, Function
from ...ir.formats import format_ftype
from ..passes import Pass, GlamPassContext
from ..utils import static_formats
from .scalar_formats import ScalarFormatAnalysis


class FormatResolutionPass(Pass[Function]):
    """Pass that records the format of each alias of the function."""

    def run(self, program: Function, context: GlamPassContext) -> Function:
        context.set_result(self, static_formats(program))
        return program


def runtime_ftypes(
    program: Function, context: GlamPassContext
) -> dict[Alias, TensorFType]:
    """The ftype of each alias of program. Arguments have the ftypes of the
    runtime arguments, which conform to their formats, and other aliases the
    ftypes of their formats, as found by FormatResolutionPass and
    ScalarFormatAnalysis."""
    if context.args is None:
        raise ValueError("runtime_ftypes needs runtime arguments")
    ftypes = {
        alias: tensor.ftype
        for alias, tensor in zip(program.args, context.args, strict=True)
    }
    formats = {
        **context.get_result(FormatResolutionPass),
        **context.get_result(ScalarFormatAnalysis),
    }
    for alias, fmt in formats.items():
        if alias not in ftypes:
            ftypes[alias] = format_ftype(fmt)
    return ftypes
