from . import nodes as glm
from .rewrite.active_set import apply_active_set_annotation, rewrite_active_set_annotation
from .rewrite.early_exit import apply_early_exit
from .symbolic.environment import Namespace


def optimize(prgm: glm.GlamBody, input_var_list: list[str]) -> glm.GlamBody:
    opt_glam_body = []
    namespace = Namespace(prgm, input_var_list)

    for body in prgm.bodies:
        if isinstance(body, glm.GlamLoop):
            body = apply_active_set_annotation(body, namespace)
        opt_glam_body.append(body)
    prgm = glm.GlamBody(tuple(opt_glam_body))

    prgm = apply_early_exit(prgm, namespace)
    prgm = rewrite_active_set_annotation(prgm)
    return prgm
