import re
from collections import defaultdict
from .term import PostOrderDFS
from ..nodes import GlamEinsum


class Namespace:
    """
        Namespace

    A namespace for managing variable names and aesthetic fresh variable
    generation.  You can construct a namespace from an existing tree of `Term`s
    to avoid name collisions.
    """

    def __init__(self, root=None, input_var_list=[]):
        self.counts = defaultdict(int)

        if root is not None:
            for node in PostOrderDFS(root):
                if isinstance(node, GlamEinsum) and node.tns.name not in self.counts:
                    self.freshen(node.tns.name)

        for input_var in input_var_list:
            if input_var not in self.counts:
                self.freshen(input_var)

    def freshen(self, *tags) -> str:
        """
        Generate a fresh variable name based on the provided tags.
        """
        name = "_".join(str(tag) for tag in tags)
        m = re.match(r"^(.*)_(\d*)$", name)
        if m is None:
            tag = name
            n = 1
        else:
            tag = m.group(1)
            n = int(m.group(2))
        n = max(self.counts[tag] + 1, n)
        self.counts[tag] = n
        if n == 1:
            return tag
        return f"{tag}_{n}"
