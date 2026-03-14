from ..frontend.nodes import Literal, Access, Call, Index, Alias, GlamExpression
from .errors import PreprocessError


def get_tns_in_expr(expr: GlamExpression) -> tuple[Alias, ...]:
    """Helper function to get all the tensors in an expression."""
    match expr:
        case Literal(_):
            return None
        case Access(tns, _):
            return tns
        case Call(_, args):
            res = [get_tns_in_expr(arg) for arg in args]
            return list(filter(lambda item: item is not None, res))
        case _:
            raise PreprocessError(
                f"get_tns_in_expr encounted an unrecognized node: {type(expr)}"
            )
