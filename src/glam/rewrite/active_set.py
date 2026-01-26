from .. import nodes as glm
from dataclasses import dataclass
from ..symbolic.environment import Namespace
from ..op import Op, test_optype


@dataclass(eq=True, frozen=True)
class GlamActiveSetConsumer(glm.GlamEinsum):
    active_predicate: tuple[glm.Access, ...]


@dataclass(eq=True, frozen=True)
class GlamActiveSetProducer(glm.GlamNode):
    # tuple format: (prev, active_set, dim)
    producer_var: tuple[(glm.Alias, glm.Alias, glm.Literal), ...]
    body: glm.GlamEinsum | GlamActiveSetConsumer | glm.GlamLoop


active_suffix = "_active"
prev_suffix = "_prev"


def _get_updated_vars(root: glm.GlamLoop):
    """
    Helper function that recursively loops through the body of a loop
    to identify all the variables that are being updated in the loop.

    Returns: A set of tuple(variable_name, dimension)
    """
    updated_vars = set()
    for body in root.bodies:
        if isinstance(body, glm.GlamEinsum):
            updated_vars.add((body.tns.name, len(body.idxs)))
        elif isinstance(body, GlamActiveSetProducer):
            updated_vars.add((body.body.tns.name, len(body.body.idxs)))
        elif isinstance(body, glm.GlamLoop):
            updated_vars.update(_get_updated_vars(body))
        else:
            raise Exception("Unexpected body node!")
    return updated_vars


def _get_active_set_predicate(ein: glm.GlamEinsum, active_var_map: dict):
    """
    Loops through the arguments of an einsum expression and returns a
    list of labelled active set access that needed to be added as a predicate.
    Output Format: list[tuple(var, active_access)]
    """
    labelled_pred = []

    assert isinstance(ein.arg, glm.Call)
    for child in ein.arg.children:
        if isinstance(child, glm.Access) and child.tns.name in active_var_map:
            active_set_name = active_var_map[child.tns.name][1]
            labelled_pred.append(
                (
                    child.tns.name,
                    glm.Access(glm.Alias(active_set_name), child.idxs),
                )
            )

    return labelled_pred


def _add_annotation(loop_body_list: list, updated_var_list: list, namespace: Namespace):
    """
    Loops through the loop body and identified einsums that can benefit from
    active set optimization. Einsums that can benefit from the optimization are
    annotated as Consumers. To prevent adjacent consumers from recomputing the
    active set, we loop through the list of consumers and wrap the first consumer
    in a list of adjacent consumers (i.e. where the consumed variable is not updated)
    with a producer annotation.

    The conditions for an einsum to benefit from the
    optimization is
        - Operation must be idempotent
        - Operation must involve a reduction of a non-constant value
    """

    active_var_map = {}
    for var, _ in updated_var_list:
        active_var_map[var] = (
            namespace.freshen(var + prev_suffix),
            namespace.freshen(var + active_suffix),
        )

    initd_active_var_set = set()
    output_list = []
    for body in loop_body_list:
        if isinstance(body, glm.GlamEinsum):
            tns_tup = (body.tns.name, len(body.idxs))
            active_var_map[tns_tup[0]] = (
                namespace.freshen(tns_tup[0] + prev_suffix),
                namespace.freshen(tns_tup[0] + active_suffix),
            )

            # Test if active set optimization can be applied
            if (
                isinstance(body.arg, glm.Call)
                and test_optype(body.op.val, Op.IDEMPOTENT)
                and len(body.arg.get_idxs()) > len(body.idxs)
            ):
                labelled_pred = _get_active_set_predicate(body, active_var_map)
                body = GlamActiveSetConsumer(
                    active_predicate=tuple(
                        [active_access for _, active_access in labelled_pred]
                    ),
                    op=body.op,
                    tns=body.tns,
                    idxs=body.idxs,
                    arg=body.arg,
                )

                pred_set = set(
                    [
                        (var, len(active_set_access.idxs))
                        for var, active_set_access in labelled_pred
                    ]
                )
                set_diff = pred_set - initd_active_var_set
                if len(set_diff) > 0:
                    body = GlamActiveSetProducer(
                        producer_var=tuple(
                            [
                                (
                                    *[glm.Alias(x) for x in active_var_map[var]],
                                    glm.Literal(dim),
                                )
                                for var, dim in set_diff
                            ]
                        ),
                        body=body,
                    )
                    initd_active_var_set.update(set_diff)

            initd_active_var_set.discard(tns_tup)
        elif (body, glm.GlamLoop):
            initd_active_var_set.difference_update(_get_updated_vars(body))
        output_list.append(body)
    return output_list


def apply_active_set_annotation(root: glm.GlamLoop, namespace: Namespace):
    """
    Calls a series of helper functions to convert a GLAM loop into
    an IR where einsums statements are annotated as producers and consumers.
    This IR assists in the rewrite of GLAM program to introduce active set
    optimization.
    """

    updated_var_list = _get_updated_vars(root)

    loop_body_list = []
    for body in root.bodies:
        if isinstance(body, glm.GlamLoop):
            loop_body_list.append(apply_active_set_annotation(body, namespace))
        else:
            loop_body_list.append(body)

    annotated_ir_list = _add_annotation(loop_body_list, updated_var_list, namespace)

    return glm.GlamLoop(cond=root.cond, bodies=tuple(annotated_ir_list))


def rewrite_active_set_annotation(root: glm.GlamNode):
    """
    Convert active set producer/consumer annotations to concrete glam nodes.
    """
    match root:
        case glm.GlamBody(bodies):
            glam_body = []
            for body in bodies:
                rw = rewrite_active_set_annotation(body)
                if isinstance(rw, list):
                    glam_body += rw
                else:
                    glam_body.append(rw)
            return glm.GlamBody(tuple(glam_body))
        case glm.GlamLoop(cond, bodies):
            var_needing_defn = set()
            for body in bodies:
                if isinstance(body, GlamActiveSetProducer):
                    for prev_var, _, dim in body.producer_var:
                        var_needing_defn.add((prev_var, dim.val))

            output = []
            if len(var_needing_defn) > 0:
                for var, dim in var_needing_defn:
                    idxs = tuple([glm.Index(f"i_{idx}") for idx in range(dim)])
                    output.append(
                        glm.GlamEinsum(
                            op=glm.Literal("overwrite"),
                            tns=var,
                            idxs=idxs,
                            arg=glm.Access(
                                tns=glm.Alias(
                                    # TODO: find a cleaner way to map active_set_name
                                    # to original variable name
                                    var.name.rsplit(prev_suffix, 1)[0]
                                ),
                                idxs=idxs,
                            ),
                        ),
                    )

            glam_body = []
            for body in bodies:
                rw = rewrite_active_set_annotation(body)
                if isinstance(rw, list):
                    glam_body += rw
                else:
                    glam_body.append(rw)

            output.append(glm.GlamLoop(cond, tuple(glam_body)))
            return output
        case GlamActiveSetConsumer(op, tns, idxs, arg, active_predicate):
            if len(active_predicate) > 1:
                predicate = glm.Call(
                    op=glm.Literal("||"),
                    args=tuple([pred for pred in active_predicate]),
                )
            else:
                predicate = active_predicate[0]
            return glm.GlamMaskedEinsum(
                op=op, tns=tns, idxs=idxs, arg=arg, mask=predicate, double_buffer=None
            )
        case GlamActiveSetProducer(producer_var, body):
            rw = []

            # Appending AST: tns_active[..] = tns[..] != tns_prev[..]
            for prev, active_set, dim in producer_var:
                idxs = tuple([glm.Index(f"i_{idx}") for idx in range(dim.val)])
                rw.append(
                    glm.GlamEinsum(
                        op=glm.Literal("overwrite"),
                        tns=active_set,
                        idxs=idxs,
                        arg=glm.Call(
                            op=glm.Literal("!="),
                            args=(
                                glm.Access(
                                    tns=glm.Alias(body.tns.name),
                                    idxs=idxs,
                                ),
                                glm.Access(
                                    tns=prev,
                                    idxs=idxs,
                                ),
                            ),
                        ),
                    )
                )

            # Appending AST: tns_prev[..] = tns[..]
            for prev, _, dim in producer_var:
                idxs = tuple([glm.Index(f"i_{idx}") for idx in range(dim.val)])
                rw.append(
                    glm.GlamEinsum(
                        op=glm.Literal("overwrite"),
                        tns=prev,
                        idxs=idxs,
                        arg=glm.Access(
                            tns=glm.Alias(body.tns.name),
                            idxs=idxs,
                        ),
                    )
                )

            body_rewrite = rewrite_active_set_annotation(body)
            if isinstance(body, GlamActiveSetConsumer):
                body_rewrite = glm.GlamMaskedEinsum(
                    op=body_rewrite.op,
                    tns=body_rewrite.tns,
                    idxs=body_rewrite.idxs,
                    arg=body_rewrite.arg,
                    mask=body_rewrite.mask,
                    double_buffer=producer_var[0][0],
                )

            # TODO: handle loop case by updating double buffers for all consumers
            # that have a prev buffer created before hand.

            rw.append(body_rewrite)
            return rw
        case glm.GlamTree():
            return root
        case _:
            raise Exception("Unknown node enountered!")
