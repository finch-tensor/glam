from .. import nodes as glm
from dataclasses import dataclass
from ..symbolic.environment import Namespace


@dataclass(eq=True, frozen=True)
class GlamActiveSetConsumer(glm.GlamEinsum):
    active_predicate: tuple[glm.Access, ...]


@dataclass(eq=True, frozen=True)
class GlamActiveSetProducer(glm.GlamNode):
    # tuple format: (prev, active_set, dim)
    producer_var: tuple[(glm.Alias, glm.Alias, glm.Literal), ...]
    body: glm.GlamEinsum | GlamActiveSetConsumer | glm.GlamLoop


idempotent_ops = [
    "min",
    "max",
]

# TODO: we need to be able to infer this dynamically
fill_value = 0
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


def _get_active_set_predicate(ein: glm.GlamEinsum, updated_var_map: dict):
    """
    Loops through the arguments of an einsum expression and returns a
    list of active set access that needed to be added as a predicate.
    """
    predicate = []

    assert isinstance(ein.arg, glm.Call)
    for child in ein.arg.children:
        if isinstance(child, glm.Access) and child.tns.name in updated_var_map:
            active_set_name = updated_var_map[child.tns.name][1]
            predicate.append(glm.Access(glm.Alias(active_set_name), child.idxs))

    return predicate


def _add_active_set_consumers(loop_body_list: list, updated_var_map: dict):
    """
    Loops through the loop body and identified einsums that can benefit from
    active set optimization. The conditions for an einsum to benefit from the
    optimization is
        - Operation must be idempotent
        - Operation must involve a reduction of a non-constant value
    """
    output_list = []
    for body in loop_body_list:
        if (
            isinstance(body, glm.GlamEinsum)
            and isinstance(body.arg, glm.Call)
            and body.op.val in idempotent_ops
            and len(body.arg.get_idxs()) > len(body.idxs)
        ):
            output_list.append(
                GlamActiveSetConsumer(
                    active_predicate=tuple(
                        _get_active_set_predicate(body, updated_var_map)
                    ),
                    op=body.op,
                    tns=body.tns,
                    idxs=body.idxs,
                    arg=body.arg,
                )
            )
        else:
            output_list.append(body)
    return output_list


def _add_active_set_producers(
    loop_body_list: list, producer_set: set, updated_var_map: dict
):
    """
    Adds producers for the various consumers in the IR. The addition of producers is a two part process.
    The function identifies which version of the pass is being invoked using the following logic
        - First pass if producer_set variable is None
        - Second pass otherwise
        - The function bails after the second pass if the producer set is not emptied.

    Both passes loop through the IR in the reverse order and annotate statements as producers
    if there is an entry for them in the producer set.

    The difference between the first and the second pass is that in the first pass the set is populated each time
    a consumer is identified whereas in the second pass does not do an update for consumers and instead tries to
    empty out the producer set. The necessity of the second pass is that some producers may occur after consumers
    with the expectation being that the active set of the previous iteration needs to be used.
    """
    first_pass = False
    if producer_set is None:
        first_pass = True
        producer_set = set()

    output_list = []
    for body in reversed(loop_body_list):
        if first_pass and isinstance(body, GlamActiveSetConsumer):
            for consumer_vars in body.active_predicate:
                producer_set.add(consumer_vars.tns.name)

        if isinstance(body, glm.GlamEinsum):
            prev_var_name, active_set_name, dim = updated_var_map[body.tns.name]
            if active_set_name in producer_set:
                output_list.append(
                    GlamActiveSetProducer(
                        body=body,
                        producer_var=tuple(
                            [
                                (
                                    glm.Alias(prev_var_name),
                                    glm.Alias(active_set_name),
                                    glm.Literal(dim),
                                )
                            ]
                        ),
                    ),
                )
                producer_set.remove(active_set_name)
            else:
                output_list.append(body)

        elif isinstance(body, glm.GlamLoop):
            loop_updated_var_set = [var_name for var_name, _ in _get_updated_vars(body)]

            producer_vars = []
            for tns_name in loop_updated_var_set:
                prev_var_name, active_set_name, dim = updated_var_map[tns_name]
                if active_set_name in producer_set:
                    producer_vars.append((prev_var_name, active_set_name, dim))

            if len(producer_vars) > 0:
                output_list.append(
                    GlamActiveSetProducer(
                        body=body,
                        producer_var=tuple(
                            [
                                (glm.Alias(prev), glm.Alias(active), glm.Literal(dim))
                                for prev, active, dim in producer_vars
                            ]
                        ),
                    ),
                )

                for _, active_set_var, _ in producer_vars:
                    producer_set.discard(active_set_var)
            else:
                output_list.append(body)
        else:
            output_list.append(body)

    # Reversing the list since it was appended to in reverse order
    output_list.reverse()

    if len(producer_set) > 0 and not first_pass:
        raise Exception(
            "[Active Set Optimization] Producer set failed to be emptied after two passes!"
        )
    elif len(producer_set) > 0:
        return _add_active_set_producers(output_list, producer_set, updated_var_map)
    return output_list


def apply_active_set_annotation(
    root: glm.GlamLoop, namespace: Namespace, updated_var_map: dict = None
):
    """
    Calls a series of helper functions to convert a GLAM loop into
    an IR where einsums statements are annotated as producers and consumers.
    This IR assists in the rewrite of GLAM program to introduce active set
    optimization.

    To avoid recursive calls (in the case of nested loops) from generating new
    variable names the updated_var_map is passed as an argument. In the
    base call this value should be set to None.
    """
    if updated_var_map is None:
        updated_var_map = {}
        for var_name, var_idxs in _get_updated_vars(root):
            # tuple format: (prev_var_name, active_var_name, dim)
            updated_var_map[var_name] = (
                namespace.freshen(var_name + prev_suffix),
                namespace.freshen(var_name + active_suffix),
                var_idxs,
            )

    loop_body_list = []
    for body in root.bodies:
        if isinstance(body, glm.GlamLoop):
            loop_body_list.append(
                apply_active_set_annotation(body, namespace, updated_var_map)
            )
        else:
            loop_body_list.append(body)

    cnsmr_ir_list = _add_active_set_consumers(loop_body_list, updated_var_map)

    # TODO: Add one more pass for producers so that we can distinguish between
    # prev producers and active producers. The active producer has to always be the last
    # producer occurence whereas the prev producer has the always be the first before
    # a consumer.
    opt_ir = _add_active_set_producers(cnsmr_ir_list, None, updated_var_map)

    return glm.GlamLoop(cond=root.cond, bodies=tuple(opt_ir))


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
            glam_body = []
            for body in bodies:
                rw = rewrite_active_set_annotation(body)
                if isinstance(rw, list):
                    glam_body += rw
                else:
                    glam_body.append(rw)

            produce_set = set()
            var_needing_defn = set()
            for body in bodies:
                if isinstance(body, GlamActiveSetProducer):
                    # This is done so that we can verify the consumer portion
                    body = body.body

                if isinstance(body, GlamActiveSetConsumer):
                    for active_set_var in body.active_predicate:
                        if active_set_var.tns not in produce_set:
                            var_needing_defn.add(
                                (active_set_var.tns, len(active_set_var.idxs))
                            )

                if isinstance(body, GlamActiveSetProducer):
                    for _, active_set_name, _ in body.producer_var:
                        produce_set.add(active_set_name)

            output = []
            if len(var_needing_defn) > 0:
                for var, dim in var_needing_defn:
                    idxs = tuple([glm.Index(f"i_{idx}") for idx in range(dim)])
                    output.append(
                        glm.GlamEinsum(
                            op=glm.Literal("overwrite"),
                            tns=var,
                            idxs=idxs,
                            arg=glm.Call(
                                op=glm.Literal("not_equal"),
                                args=(
                                    glm.Access(
                                        tns=glm.Alias(
                                            # TODO: find a cleaner way to map active_set_name
                                            # to original variable name
                                            var.name.rsplit(active_suffix, 1)[0]
                                        ),
                                        idxs=idxs,
                                    ),
                                    glm.Literal(fill_value),
                                ),
                            ),
                        ),
                    )
            output.append(glm.GlamLoop(cond, tuple(glam_body)))
            return output
        case GlamActiveSetConsumer(op, tns, idxs, arg, active_predicate):
            if len(active_predicate) > 1:
                predicate = glm.Call(
                    op=glm.Literal("logical_or"),
                    args=tuple([pred for pred in active_predicate]),
                )
            else:
                predicate = active_predicate[0]
            return glm.GlamEinsum(
                op=op,
                tns=tns,
                idxs=idxs,
                arg=glm.Call(op=glm.Literal("multiply"), args=(predicate, arg)),
            )
        case GlamActiveSetProducer(producer_var, body):
            rw = []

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

            rw.append(rewrite_active_set_annotation(body))

            for _, active_set, dim in producer_var:
                idxs = tuple([glm.Index(f"i_{idx}") for idx in range(dim.val)])
                rw.append(
                    glm.GlamEinsum(
                        op=glm.Literal("overwrite"),
                        tns=active_set,
                        idxs=idxs,
                        arg=glm.Call(
                            op=glm.Literal("not_equal"),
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

            return rw
        case glm.GlamEinsum():
            return root
        case _:
            raise Exception("Unknown node enountered!")
