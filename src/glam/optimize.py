from . import nodes as glm
from .rewrite.active_set import apply_active_set_annotation
from .symbolic.environment import Namespace


def optimize(prgm: glm.GlamBody, input_var_list: list[str]) -> glm.GlamBody:
    opt_glam_body = []
    namespace = Namespace(prgm, input_var_list)

    for body in prgm.bodies:
        if isinstance(body, glm.GlamLoop):
            body = apply_active_set_annotation(body, namespace)
        opt_glam_body.append(body)
    prgm = glm.GlamBody(tuple(opt_glam_body))

    prgm = apply_early_stop(prgm, namespace)
    return prgm


def apply_early_stop(root: glm.GlamNode, namespace: Namespace):
    # TODO: Add logic to traverse through statements outside to loop to develop a list of variables
    # that are used outside the loop. This is used to see if we can ignore certain statements in the
    # loop when deciding if we can early stop.
    return root
