class SyntaxError(Exception):
    """Base class for all syntax errors identified by Glam Parser."""
    pass

class SemanticError(Exception):
    """Base class for all semantic errors identified by Glam Parser."""
    pass