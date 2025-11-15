from . import nodes as glm
from dataclasses import dataclass
from .symbolic.environment import Namespace


def optimize(prgm: glm.GlamBody, input_var_list: list[str]) -> glm.GlamBody:
    opt_glam_body = []
    namespace = Namespace(prgm, input_var_list)

    for body in prgm.bodies:
        if isinstance(body, glm.GlamLoop):
            as_opt_body = apply_active_set(body, namespace)
            as_es_opt_body = apply_early_stop(as_opt_body, namespace)
            opt_glam_body.append(as_es_opt_body)
        else:
            opt_glam_body.append(body)
    return glm.GlamBody(tuple(opt_glam_body))


@dataclass(eq=True, frozen=True)
class GlamActiveSetConsumer(glm.GlamTree):
    body: glm.GlamEinsum
    active_predicate: tuple[glm.Access, ...]

    @property
    def children(self):
        return [*self.body.children, *self.active_predicate]


@dataclass(eq=True, frozen=True)
class GlamActiveSetProducer(glm.GlamNode):
    prev: glm.Alias
    active_set: glm.Alias
    body: glm.GlamEinsum | GlamActiveSetConsumer


idempotent_ops = [
    "min",
    "max",
]


def _get_active_set_predicate(ein: glm.GlamEinsum, updated_var_map: dict):
    predicate = []

    assert isinstance(ein.arg, glm.Call)
    for child in ein.arg.children:
        if isinstance(child, glm.Access) and child.tns.name in updated_var_map:
            active_set_name = updated_var_map[child.tns.name][1]
            predicate.append(glm.Access(glm.Alias(active_set_name), child.idxs))

    return predicate


def _is_active_set_applicable(ein: glm.GlamEinsum):
    # [COND 1]: Operation must be idempotent
    # [COND 2]: Operation must involve atleast one non-constant value [TODO]
    # [COND 2]: Operation must involve a reduction of a non-constant value
    return (
        ein.op.val in idempotent_ops
        and isinstance(ein.arg, glm.Call)
        and len(ein.arg.get_idxs()) > len(ein.idxs)
    )


def apply_active_set(root: glm.GlamLoop, namespace: Namespace):
    # [Step 1] Iterate through the loop body to identify all the
    # variables that are being updated through einsum statements
    # and update the map with (prev_var_name, active_var_name, dim)
    # TODO: What about nested loops?
    updated_var_map = {}
    for body in root.bodies:
        if isinstance(body, glm.GlamEinsum):
            if body.tns.name not in updated_var_map:
                var_name = body.tns.name
                updated_var_map[var_name] = (
                    namespace.freshen(var_name + "_prev"),
                    namespace.freshen(var_name + "_active"),
                    len(body.idxs),
                )

    # [Step 2] Iterate through the loop body to identify all the
    # statements that can benefit from an active set predicate
    # Conditions:
    #   - EinsumOp must be idempotent,
    #   - reduction must be over more dimensions than the active set itself
    # TODO: What about nested loops?
    opt_ir_loop_body = []
    for body in root.bodies:
        if isinstance(body, glm.GlamEinsum) and _is_active_set_applicable(body):
            opt_ir_loop_body.append(
                GlamActiveSetConsumer(
                    body, tuple(_get_active_set_predicate(body, updated_var_map))
                )
            )
        else:
            opt_ir_loop_body.append(body)

    # [Step 3] Iterate through the loop body to identify all the statements
    # that need to produce active sets.
    # TODO: What about nested loops?
    var_latest_update = {}
    for body_idx, body in enumerate(opt_ir_loop_body):
        if isinstance(body, glm.GlamEinsum):
            active_set_name = updated_var_map[body.tns.name][1]
            var_latest_update[active_set_name] = body_idx
        elif isinstance(body, GlamActiveSetConsumer):
            active_set_name = updated_var_map[body.body.tns.name][1]
            var_latest_update[active_set_name] = body_idx

            for pred in body.active_predicate:
                pred_last_set_stmt = opt_ir_loop_body[var_latest_update[pred.tns.name]]
                if isinstance(
                    pred_last_set_stmt, (glm.GlamEinsum, GlamActiveSetConsumer)
                ):
                    prev_var_name, active_set_name, _ = updated_var_map[
                        (
                            body.tns.name
                            if isinstance(pred_last_set_stmt, glm.GlamEinsum)
                            else body.body.tns.name
                        )
                    ]
                    opt_ir_loop_body[var_latest_update[pred.tns.name]] = (
                        GlamActiveSetProducer(
                            body=pred_last_set_stmt,
                            active_set=glm.Alias(active_set_name),
                            prev=glm.Alias(prev_var_name),
                        )
                    )

    return glm.GlamLoop(cond=root.cond, bodies=tuple(opt_ir_loop_body))


def apply_early_stop(root: glm.GlamNode, namespace: Namespace):
    # TODO: Add logic to traverse through statements outside to loop to develop a list of variables
    # that are used outside the loop. This is used to see if we can ignore certain statements in the
    # loop when deciding if we can early stop.
    return root


def apply_buffer_swap():
    # TODO: useful for connected components where we are assigning G_next to G. GLAM needs to realize
    # that this is an actual assign and not a buffer swap.
    pass


def rewrite_as_nodes(root: glm.GlamNode):
    match root:
        case glm.GlamBody(bodies):
            glam_body = []
            for body in bodies:
                rw = rewrite_as_nodes(body)
                if isinstance(rw, list):
                    glam_body += rw
                else:
                    glam_body.append(rw)
            return glm.GlamBody(tuple(glam_body))
        case glm.GlamLoop(cond, bodies):
            glam_body = []
            for body in bodies:
                rw = rewrite_as_nodes(body)
                if isinstance(rw, list):
                    glam_body += rw
                else:
                    glam_body.append(rw)
            # TODO: Add support where it looks through loop and initializes
            # active sets outside the loop.
            return glm.GlamLoop(cond, tuple(glam_body))
        case GlamActiveSetConsumer(body, active_predicate):
            if len(active_predicate) > 1:
                predicate = glm.Call(
                    op=glm.Literal("logical_or"),
                    args=tuple([pred for pred in active_predicate]),
                )
            else:
                predicate = active_predicate[0]
            return glm.GlamEinsum(
                op=body.op,
                tns=body.tns,
                idxs=body.idxs,
                arg=glm.Call(op=glm.Literal("multiply"), args=(predicate, body.arg)),
            )
        case GlamActiveSetProducer(prev, active_set, body):
            body = rewrite_as_nodes(body)

            rw = []
            idxs = tuple([glm.Index(f"i_{idx}") for idx in range(len(body.idxs))])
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

            rw.append(body)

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
