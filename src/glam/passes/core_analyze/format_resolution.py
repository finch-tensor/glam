"""Find the ftype of each alias of a Glam IR function, given its runtime
arguments.

The program declares the format of each tensor argument and each tensor it
creates after the function, and passes record the formats of the tensors they
add in the context, so each tensor has a single format. Scalars are left to
ScalarFormatAnalysis.
"""

from __future__ import annotations

from finch.algebra import TensorFType

from ...ir.core_nodes import Alias, Function
from ..passes import GlamPassContext
from .scalar_formats import ScalarFormatAnalysis


def runtime_ftypes(
    program: Function, context: GlamPassContext
) -> dict[Alias, TensorFType]:
    """The ftype of each alias of program. Arguments have the ftypes of the
    runtime arguments, and other aliases their formats, as recorded in the
    context and found by ScalarFormatAnalysis."""
    if context.args is None:
        raise ValueError("runtime_ftypes needs runtime arguments")
    ftypes = {
        alias: tensor.ftype
        for alias, tensor in zip(program.args, context.args, strict=True)
    }
    formats = {**context.formats, **context.get_result(ScalarFormatAnalysis)}
    for alias, fmt in formats.items():
        ftypes.setdefault(alias, fmt)
    return ftypes
