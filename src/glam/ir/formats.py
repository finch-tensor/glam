"""Finch tensor formats: the levels Finch.jl defines, and the conversion of a
TensorFormat to the ftype of a finch-tensor tensor."""

from __future__ import annotations

from finch.algebra import TensorFType, ftype, is_dynamic, np_dtype
from finch.tensor import BufferizedNDArrayFType, FiberTensorFType
from finch.tensor.level.dense_level import DenseLevelFType
from finch.tensor.level.element_level import ElementLevelFType
from finch.tensor.level.sparse_bytemap_level import SparseByteMapLevelFType
from finch.tensor.level.sparse_hash_level import SparseHashLevelFType
from finch.tensor.level.sparse_list_level import SparseListLevelFType
from finch.tensor.scalar import ScalarFType

from .core_nodes import TensorFormat

# The levels Finch.jl exports, by the names a format may use for them.
FINCH_LEVELS = frozenset(
    {
        "AtomicElement",
        "Coalesce",
        "Dense",
        "Element",
        "Mutex",
        "ParallelSparseDict",
        "Pattern",
        "RunList",
        "Separate",
        "Shard",
        "Sparse",
        "SparseBand",
        "SparseBlockList",
        "SparseByteMap",
        "SparseCOO",
        "SparseDict",
        "SparseHash",
        "SparseInterval",
        "SparseList",
        "SparsePoint",
        "SparseRunList",
    }
)

# The finch-tensor ftypes of the levels GLAM can compile, by name.
LEVEL_FTYPES = {
    "Dense": DenseLevelFType,
    "SparseList": SparseListLevelFType,
    "SparseByteMap": SparseByteMapLevelFType,
    "SparseHash": SparseHashLevelFType,
}


def format_ftype(fmt: TensorFormat) -> TensorFType:
    """The ftype of a tensor in format fmt."""
    lvl = ElementLevelFType(fill_value=fmt.fill.val)
    for level in reversed(fmt.levels):
        level_ftype = LEVEL_FTYPES.get(level)
        if level_ftype is None:
            raise NotImplementedError(f"GLAM cannot compile {level} levels")
        lvl = level_ftype(lvl)
    return FiberTensorFType(lvl)


def _levels(tensor_ftype: TensorFType) -> tuple[str, ...] | None:
    """The level names of tensor_ftype, or None when they are unknown."""
    match tensor_ftype:
        case ScalarFType():
            return ()
        case BufferizedNDArrayFType():
            return ("Dense",) * tensor_ftype.ndim
        case FiberTensorFType():
            names = {level: name for name, level in LEVEL_FTYPES.items()}
            levels = []
            lvl = tensor_ftype.lvl_t
            while not isinstance(lvl, ElementLevelFType):
                name = names.get(type(lvl))
                if name is None:
                    return None
                levels.append(name)
                lvl = lvl.lvl_t
            return tuple(levels)
        case _:
            return None


def conforms(tensor_ftype: TensorFType, fmt: TensorFormat) -> bool:
    """Whether a tensor of tensor_ftype has the format fmt. The fill of a
    scalar is its value, so only its element type is checked."""
    if np_dtype(tensor_ftype.element_type) != np_dtype(ftype(fmt.fill.val)):
        return False
    if not fmt.levels and isinstance(tensor_ftype, ScalarFType):
        return True
    levels = _levels(tensor_ftype)
    if levels is not None and levels != fmt.levels:
        return False
    fill = tensor_ftype.fill_value
    return is_dynamic(fill) or bool(fill.value == fmt.fill.val)
