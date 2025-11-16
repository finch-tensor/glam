from .. import nodes as glm
from .active_set import GlamActiveSetConsumer, GlamActiveSetProducer
from ..symbolic.environment import Namespace

active_sum_var_prefix = "active_sum"


def _get_all_non_consumers(root: glm.GlamLoop):
    non_cnsmr_var = set()
    for body in root.bodies:
        if isinstance(body, GlamActiveSetProducer):
            body = body.body
        if isinstance(body, glm.GlamLoop):
            non_cnsmr_var.update(_get_all_non_consumers(body))
        elif isinstance(body, glm.GlamEinsum) and not isinstance(
            body, GlamActiveSetConsumer
        ):
            non_cnsmr_var.update(body.tns.name)
    return non_cnsmr_var


def _is_var_read_in_code(var: str, following_code: glm.GlamNode):
    # TODO: Convert this function to _get_rhs_variables_till_lhs_is_var().
    # In the match cases when lhs becomes var return None and thats an indicator to exit
    return False


def _is_early_exit_applicable(root: glm.GlamLoop, following_code: glm.GlamBody):
    non_cnsmr_var = _get_all_non_consumers(root)

    for var in non_cnsmr_var:
        if _is_var_read_in_code(var, following_code):
            return False
    return True


def _get_active_set_predicates_rec(root: glm.GlamLoop):
    active_var = set()
    for body in root.bodies:
        if isinstance(body, GlamActiveSetProducer):
            body = body.body
        if isinstance(body, GlamActiveSetConsumer):
            active_var.update(
                [(pred.tns, len(pred.idxs)) for pred in body.active_predicate]
            )
        elif isinstance(body, glm.GlamLoop):
            active_var.update(_get_active_set_predicates_rec(body))
    return active_var


def _apply_early_exit_rewrite(
    root: glm.GlamLoop, namespace: Namespace
) -> list[glm.GlamNode]:
    active_var = _get_active_set_predicates_rec(root)
    active_sum_var_name = namespace.freshen(active_sum_var_prefix)
    return [
        glm.GlamEinsum(
            op=glm.Literal("overwrite"),
            tns=glm.Alias(active_sum_var_name),
            idxs=(),
            arg=glm.Literal(1),
        ),
        glm.GlamLoop(
            cond=glm.Call(
                op=glm.Literal("logical_and"),
                args=(
                    root.cond,
                    glm.Call(
                        op=glm.Literal("greater"),
                        args=(glm.Access(tns=glm.Alias(active_sum_var_name), idxs=())),
                    ),
                ),
            ),
            bodies=(
                *root.bodies,
                *[
                    glm.GlamEinsum(
                        op=glm.Literal("sum"),
                        tns=glm.Alias(active_sum_var_name),
                        idxs=(),
                        arg=glm.Access(
                            tns=glm.Alias(active_set_name),
                            idxs=tuple([glm.Index(f"i_{idx}") for idx in range(dim)]),
                        ),
                    )
                    for active_set_name, dim in active_var
                ],
            ),
        ),
    ]


def apply_early_exit(root: glm.GlamBody, namespace: Namespace):
    ee_opt_body = []
    for body_idx, body in enumerate(root.bodies):
        if isinstance(body, glm.GlamLoop) and _is_early_exit_applicable(
            body, glm.GlamBody(tuple(root.bodies[(body_idx + 1) :]))
        ):
            ee_opt_body += _apply_early_exit_rewrite(body, namespace)
        else:
            ee_opt_body.append(body)
    return glm.GlamBody(tuple(ee_opt_body))
