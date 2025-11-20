from . import nodes as glm
from .rewrite.active_set import (
    apply_active_set_annotation,
    rewrite_active_set_annotation,
)
from .rewrite.early_exit import apply_early_exit
from .symbolic.environment import Namespace


def optimize(prgm: glm.GlamFunction, namespace: Namespace) -> glm.GlamBody:
    prgm_body = prgm.body

    opt_glam_body = []
    for body in prgm_body.bodies:
        if isinstance(body, glm.GlamLoop):
            body = apply_active_set_annotation(body, namespace)
        opt_glam_body.append(body)
    prgm_body = glm.GlamBody(tuple(opt_glam_body))

    prgm_body = apply_early_exit(prgm_body, namespace)
    prgm_body = rewrite_active_set_annotation(prgm_body)
    return glm.GlamFunction(name=prgm.name, args=prgm.args, body=prgm_body)
