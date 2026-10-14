"""Copy the transposed reads of a kernel block into transposes of their own.

A read whose indices run against the indices its Einsum writes can't be
visited in storage order along with the write, so the read is copied into its
transpose first:

    G_T[i, j] = G[j, i] + 1

becomes

    G' = Tensor(size(G, 1), size(G, 0))
    G'[i, j] = G[j, i]
    G_T[i, j] = G'[i, j] + 1

The CFG builder puts the copy in a block of its own, which is computed
outside of Finch kernels. Only reads of matrices of a format which is
transposed outside of Finch are copied, and an Einsum which is already such a
transpose is left alone. Like RemoveReadWriteOverlapPass, the fresh aliases are created right
above the statements which write them.
"""

from __future__ import annotations

from finch.algebra import TensorFType, ffuncs
from finch.compile import size
from finch.symbolic import gensym

from ...ir.core_nodes import (
    Access,
    Alias,
    Allocation,
    Body,
    Call,
    Einsum,
    Function,
    Literal,
    Node,
)
from ..passes import GlamPassContext, Pass
from ..utils import (
    Statements,
    expression_accesses,
    is_eager_transposable,
    is_eager_transpose,
    substitute,
)


def _is_transposed_read(
    access: Access, statement: Einsum, formats: dict[Alias, TensorFType]
) -> bool:
    """Whether access reads a matrix with the two indices statement writes,
    in the opposite order, and is transposed outside of Finch."""
    match access.idxs:
        case (i, j) if i in statement.idxs and j in statement.idxs:
            return statement.idxs.index(i) > statement.idxs.index(j) and (
                is_eager_transposable(formats[access.tns])
            )
        case _:
            return False


def isolate_transposes(
    bodies: Statements, formats: dict[Alias, TensorFType]
) -> list[Node]:
    """Rewrite the statements of a kernel block so that each transposed read
    of an Einsum reads a transpose of its own. The
    formats of the transposes are added to formats."""
    rewritten: list[Node] = []
    for body in bodies:
        if not isinstance(body, Einsum) or is_eager_transpose(body, formats):
            rewritten.append(body)
            continue
        arg = body.arg
        for access in dict.fromkeys(expression_accesses(body.arg)):
            if not _is_transposed_read(access, body, formats):
                continue
            source = access.tns
            i, j = access.idxs
            fresh = Alias(gensym(source.name))
            formats[fresh] = formats[source]
            shape = tuple(Call(Literal(size), (source, Literal(k))) for k in (1, 0))
            rewritten.append(Allocation(fresh, shape))
            rewritten.append(
                Einsum(Literal(ffuncs.overwrite), fresh, (j, i), access)
            )
            arg = substitute(arg, access, Access(fresh, (j, i)))
        rewritten.append(Einsum(body.op, body.tns, body.idxs, arg))
    return rewritten


class IsolateTransposes(Pass[Function]):
    def run(self, program: Function, context: GlamPassContext) -> Function:
        cfg = context.cfg
        rewritten = cfg.map_blocks(
            lambda block: (
                isolate_transposes(tuple(block.statements), context.formats)
                if cfg.is_kernel_block(block)
                else block.statements
            )
        )
        program = Function(cfg.name, cfg.args, Body(rewritten.rebuild()))
        context.rebuild_cfg(program)
        return program
