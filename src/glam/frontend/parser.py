from __future__ import annotations

import ast
import builtins
import inspect
import operator
import textwrap
import types
from collections.abc import Callable
from typing import Any

from .. import nodes as glm

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.MatMult: operator.matmul,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}

_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda x, y: x in y,
    ast.NotIn: lambda x, y: x not in y,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
    ast.Not: operator.not_,
}

_BOOL_OPS = {
    ast.And: operator.and_,
    ast.Or: operator.or_,
}

_REV_BIN_OPS = {fn: op for op, fn in _BIN_OPS.items()}
_REV_CMP_OPS = {fn: op for op, fn in _CMP_OPS.items()}
_REV_UNARY_OPS = {fn: op for op, fn in _UNARY_OPS.items()}
_REV_BOOL_OPS = {fn: op for op, fn in _BOOL_OPS.items()}


class _GlamFunctionParser:
    def __init__(self, fn: Callable[..., Any], fn_def: ast.FunctionDef):
        self.fn = fn
        self.fn_def = fn_def
        self.globals = getattr(fn, "__globals__", {})
        self.closurevars: dict[str, Any] = {}
        if hasattr(fn, "__code__") and hasattr(fn, "__closure__") and fn.__closure__:
            for name, cell in zip(fn.__code__.co_freevars, fn.__closure__, strict=True):
                self.closurevars[name] = cell.cell_contents
        self.locals: set[str] = set()

    def parse(self) -> glm.Function:
        if len(self.fn_def.decorator_list) > 1:  # The @compile decorator is in this list
            raise self._unsupported(
                self.fn_def,
                "Decorated functions are not supported in glam parser draft.",
            )

        params = tuple(self._parse_parameter(arg) for arg in self.fn_def.args.args)
        defaults = tuple(self._parse_expr(d) for d in self.fn_def.args.defaults)
        body = self._parse_block(self.fn_def.body)
        return glm.Function(glm.Literal(self.fn_def.name), params, body, defaults)

    def _parse_parameter(self, arg: ast.arg) -> glm.Variable:
        if arg.annotation is not None:
            raise self._unsupported(arg, "Annotated parameters are not supported.")
        self.locals.add(arg.arg)
        return glm.Variable(arg.arg)

    def _parse_block(self, stmts: list[ast.stmt]) -> glm.Block:
        return glm.Block(tuple(self._parse_stmt(stmt) for stmt in stmts))

    def _parse_target(self, target: ast.expr) -> glm.GlamExpression:
        match target:
            case ast.Name(id=name):
                self.locals.add(name)
                return glm.Variable(name)
            case ast.Tuple(elts=elts):
                return glm.Call(
                    glm.Literal(tuple),
                    tuple(self._parse_target(elt) for elt in elts),
                )
            case ast.Subscript(value=val, slice=sl):
                return glm.Subscript(
                    self._parse_expr(val),
                    self._parse_slice_or_expr(sl),
                )
            case _:
                raise self._unsupported(
                    target,
                    f"Unsupported assignment target: {type(target).__name__}",
                )

    def _parse_stmt(self, stmt: ast.stmt) -> glm.GlamStatement:
        match stmt:
            case ast.Assign(targets=[target], value=value):
                lhs = self._parse_target(target)
                rhs = self._parse_expr(value)
                return glm.Assign(lhs, rhs)
            case ast.AugAssign(target=target, op=op, value=value):
                lhs = self._parse_target(target)
                rhs = glm.BinaryOp(lhs, self._parse_op(op), self._parse_expr(value))
                return glm.Assign(lhs, rhs)
            case ast.Expr(value=value):
                return glm.ExprStmt(self._parse_expr(value))
            case ast.If(test=test, body=body, orelse=orelse):
                else_block = self._parse_block(orelse) if orelse else None
                return glm.If(
                    self._parse_expr(test), self._parse_block(body), else_block
                )
            case ast.While(test=test, body=body, orelse=[]):
                return glm.While(self._parse_expr(test), self._parse_block(body))
            case ast.For(target=ast.Name(id=name), iter=iterable, body=body, orelse=[]):
                self.locals.add(name)
                return glm.For(
                    glm.Variable(name),
                    self._parse_expr(iterable),
                    self._parse_block(body),
                )
            case ast.Return(value=None):
                return glm.Return(())
            case ast.Return(value=value):
                assert value is not None
                match value:
                    case ast.Tuple(elts=elts):
                        return glm.Return(tuple(self._parse_expr(elt) for elt in elts))
                    case _:
                        return glm.Return((self._parse_expr(value),))
            case ast.Break():
                return glm.Break()
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                raise self._unsupported(
                    stmt,
                    "Local functions are not supported in glam parser draft.",
                )
            case ast.For(orelse=orelse) if orelse:
                raise self._unsupported(stmt, "For-else blocks are not supported.")
            case ast.While(orelse=orelse) if orelse:
                raise self._unsupported(stmt, "While-else blocks are not supported.")
            case _:
                raise self._unsupported(
                    stmt,
                    f"Unsupported statement type: {type(stmt).__name__}",
                )

    def _parse_slice_or_expr(self, expr: ast.expr) -> glm.GlamExpression:
        match expr:
            case ast.Slice(lower=lower, upper=upper, step=step):
                return glm.Slice(
                    self._parse_expr(lower) if lower is not None else glm.Literal(None),
                    self._parse_expr(upper) if upper is not None else glm.Literal(None),
                    self._parse_expr(step) if step is not None else glm.Literal(None),
                )
            case ast.Tuple(elts=elts):
                return glm.Call(
                    glm.Literal(tuple),
                    tuple(self._parse_slice_or_expr(elt) for elt in elts),
                )
            case _:
                return self._parse_expr(expr)

    def _parse_expr(self, expr: ast.expr) -> glm.GlamExpression:
        match expr:
            case ast.Constant(value=value):
                return glm.Literal(value)
            case ast.Name(id=name):
                return self._parse_name(name)
            case ast.Call(func=func, args=args, keywords=keywords):
                parsed_args = tuple(self._parse_expr(arg) for arg in args)
                parsed_kwargs = tuple(
                    glm.Keyword(kw.arg, self._parse_expr(kw.value))
                    for kw in keywords
                    if kw.arg is not None
                )
                return glm.Call(
                    self._parse_expr(func),
                    parsed_args,
                    parsed_kwargs,
                )
            case ast.Subscript(value=val, slice=sl):
                return glm.Subscript(
                    self._parse_expr(val),
                    self._parse_slice_or_expr(sl),
                )
            case ast.Slice(lower=lower, upper=upper, step=step):
                return glm.Slice(
                    self._parse_expr(lower) if lower is not None else glm.Literal(None),
                    self._parse_expr(upper) if upper is not None else glm.Literal(None),
                    self._parse_expr(step) if step is not None else glm.Literal(None),
                )
            case ast.BinOp(left=left, op=op, right=right):
                return glm.BinaryOp(
                    self._parse_expr(left),
                    self._parse_op(op),
                    self._parse_expr(right),
                )
            case ast.Compare(left=left, ops=[op], comparators=[right]):
                return glm.Compare(
                    self._parse_expr(left),
                    self._parse_op(op),
                    self._parse_expr(right),
                )
            case ast.Compare() as cmp if len(cmp.ops) > 1:
                return self._parse_chained_compare(cmp)
            case ast.BoolOp(op=op, values=values) if len(values) >= 2:
                return self._parse_bool_op(op, values)
            case ast.UnaryOp(op=op, operand=operand):
                return glm.Call(self._parse_op(op), (self._parse_expr(operand),))
            case ast.Tuple(elts=elts):
                return glm.Call(
                    glm.Literal(tuple),
                    tuple(self._parse_expr(elt) for elt in elts),
                )
            case ast.IfExp(test=test, body=body, orelse=orelse):
                return glm.Call(
                    glm.Literal(lambda cond, t, f: t if cond else f),
                    (
                        self._parse_expr(test),
                        self._parse_expr(body),
                        self._parse_expr(orelse),
                    ),
                )
            case ast.Attribute(value=value, attr=attr):
                base = self._parse_expr(value)
                return glm.Call(glm.Literal(getattr), (base, glm.Literal(attr)))
            case ast.Break():
                return glm.Break()  # type: ignore[return-value]
            case _:
                raise self._unsupported(
                    expr,
                    f"Unsupported expression type: {type(expr).__name__}",
                )

    def _parse_name(self, name: str) -> glm.GlamExpression:
        if name in self.locals:
            return glm.Variable(name)
        if name in self.closurevars:
            return glm.Literal(self.closurevars[name])
        if name in self.globals:
            return glm.Literal(self.globals[name])
        if hasattr(builtins, name):
            return glm.Literal(getattr(builtins, name))
        return glm.Variable(name)

    def _parse_op(
        self, op: ast.operator | ast.unaryop | ast.boolop | ast.cmpop
    ) -> glm.Literal:
        op_type: Any = type(op)
        for table in (_BIN_OPS, _UNARY_OPS, _BOOL_OPS, _CMP_OPS):
            fn = table.get(op_type)
            if fn is not None:
                return glm.Literal(fn)
        raise self._unsupported(op, f"Unsupported operator type: {type(op).__name__}")

    def _parse_chained_compare(self, cmp: ast.Compare) -> glm.GlamExpression:
        first = glm.Compare(
            self._parse_expr(cmp.left),
            self._parse_op(cmp.ops[0]),
            self._parse_expr(cmp.comparators[0]),
        )
        expr: glm.GlamExpression = first
        for i in range(1, len(cmp.ops)):
            next_cmp = glm.Compare(
                self._parse_expr(cmp.comparators[i - 1]),
                self._parse_op(cmp.ops[i]),
                self._parse_expr(cmp.comparators[i]),
            )
            expr = glm.BinaryOp(expr, glm.Literal(operator.and_), next_cmp)
        return expr

    def _parse_bool_op(
        self, op: ast.boolop, values: list[ast.expr]
    ) -> glm.GlamExpression:
        expr = self._parse_expr(values[0])
        op_lit = self._parse_op(op)
        for value in values[1:]:
            expr = glm.BinaryOp(expr, op_lit, self._parse_expr(value))
        return expr

    def _unsupported(self, node: ast.AST, message: str) -> ValueError:
        lineno = getattr(node, "lineno", "?")
        return ValueError(f"{message} (line {lineno})")


def parse_glam_function(fn: Callable[..., Any]) -> glm.Function:
    source = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(source)
    fn_name = getattr(fn, "__name__", None)

    for node in tree.body:
        match node:
            case ast.FunctionDef(name=name) if fn_name is None or name == fn_name:
                return _GlamFunctionParser(fn, node).parse()
            case ast.AsyncFunctionDef(name=name) if fn_name is None or name == fn_name:
                raise ValueError(
                    "Async functions are not supported in glam parser draft."
                )

    raise ValueError("Expected a top-level Python function definition.")


def parse_glam_module(*functions: Callable[..., Any]) -> glm.Module:
    return glm.Module(tuple(parse_glam_function(fn) for fn in functions))


def parse_function(fn: Callable[..., Any]) -> glm.Function:
    return parse_glam_function(fn)


def parse_glam(fn: Callable[..., Any]) -> glm.Function:
    return parse_glam_function(fn)


class _GlamToPythonAST:
    def __init__(self) -> None:
        self._bool_fns = tuple(_REV_BOOL_OPS)
        self._extra_globals: dict[str, Any] = {}

    def parse_function(self, function: glm.Function) -> ast.FunctionDef:
        if not isinstance(function.name.val, str):
            raise ValueError("Glam function name must be a string literal.")

        defaults = [self._expr_to_ast(d) for d in function.defaults]
        args = ast.arguments(
            posonlyargs=[],
            args=[
                ast.arg(arg=param.name, annotation=None) for param in function.params
            ],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=defaults,
            vararg=None,
            kwarg=None,
        )

        body = [self._stmt_to_ast(stmt) for stmt in function.body.body]
        if len(body) == 0:
            body = [ast.Pass()]

        return ast.FunctionDef(  # type: ignore # noqa: PGH003
            name=function.name.val,
            args=args,
            body=body,
            decorator_list=[],
            returns=None,
            type_comment=None,
            type_params=[],
        )

    def parse_module(self, module: glm.Module) -> ast.Module:
        return ast.Module(
            body=[self.parse_function(function) for function in module.functions],
            type_ignores=[],
        )

    def _stmt_to_ast(self, stmt: glm.GlamStatement) -> ast.stmt:
        match stmt:
            case glm.Assign(lhs=lhs, rhs=rhs):
                return ast.Assign(
                    targets=[self._target_to_ast(lhs)],
                    value=self._expr_to_ast(rhs),
                )
            case glm.ExprStmt(value=value):
                return ast.Expr(value=self._expr_to_ast(value))
            case glm.If(cond=cond, then_body=then_body, else_body=else_body):
                return ast.If(
                    test=self._expr_to_ast(cond),
                    body=self._block_to_ast(then_body),
                    orelse=self._block_to_ast(else_body)
                    if else_body is not None
                    else [],
                )
            case glm.While(cond=cond, body=body):
                return ast.While(
                    test=self._expr_to_ast(cond),
                    body=self._block_to_ast(body),
                    orelse=[],
                )
            case glm.For(target=glm.Variable(name=name), iterable=iterable, body=body):
                return ast.For(
                    target=ast.Name(id=name, ctx=ast.Store()),
                    iter=self._expr_to_ast(iterable),
                    body=self._block_to_ast(body),
                    orelse=[],
                    type_comment=None,
                )
            case glm.Return(values=values):
                if len(values) == 0:
                    return ast.Return(value=None)
                if len(values) == 1:
                    return ast.Return(value=self._expr_to_ast(values[0]))
                return ast.Return(
                    value=ast.Tuple(
                        elts=[self._expr_to_ast(value) for value in values],
                        ctx=ast.Load(),
                    )
                )
            case glm.Break():
                return ast.Break()
            case _:
                raise ValueError(
                    f"Unsupported glam statement type: {type(stmt).__name__}"
                )

    def _slice_or_expr_to_ast(self, sl: glm.GlamExpression) -> ast.expr:
        match sl:
            case glm.Slice(lower=lower, upper=upper, step=step):
                return ast.Slice(
                    lower=self._expr_to_ast(lower) if lower != glm.Literal(None) else None,
                    upper=self._expr_to_ast(upper) if upper != glm.Literal(None) else None,
                    step=self._expr_to_ast(step) if step != glm.Literal(None) else None,
                )
            case glm.Call(fn=glm.Literal(val=fn), args=args) if fn is tuple:
                return ast.Tuple(
                    elts=[self._slice_or_expr_to_ast(arg) for arg in args],
                    ctx=ast.Load(),
                )
            case _:
                return self._expr_to_ast(sl)

    def _target_to_ast(self, target: glm.GlamExpression) -> ast.expr:
        match target:
            case glm.Variable(name=name):
                return ast.Name(id=name, ctx=ast.Store())
            case glm.Call(fn=glm.Literal(val=fn), args=args) if fn is tuple:
                return ast.Tuple(
                    elts=[self._target_to_ast(arg) for arg in args],
                    ctx=ast.Store(),
                )
            case glm.Subscript(value=val, slice=sl):
                return ast.Subscript(
                    value=self._expr_to_ast(val),
                    slice=self._slice_or_expr_to_ast(sl),
                    ctx=ast.Store(),
                )
            case _:
                raise ValueError(
                    f"Unsupported glam assignment target: {type(target).__name__}"
                )

    def _block_to_ast(self, block: glm.Block) -> list[ast.stmt]:
        body = [self._stmt_to_ast(stmt) for stmt in block.body]
        return body if len(body) > 0 else [ast.Pass()]

    def _expr_to_ast(self, expr: glm.GlamExpression) -> ast.expr:
        match expr:
            case glm.Variable(name=name):
                return ast.Name(id=name, ctx=ast.Load())
            case glm.Literal(val=value):
                return self._literal_to_expr(value)
            case glm.Keyword(arg=arg, value=val):
                return ast.keyword(arg=arg, value=self._expr_to_ast(val))
            case glm.Call(fn=fn, args=args, kwargs=kwargs):
                if isinstance(fn, glm.Literal) and fn.val is tuple:
                    return ast.Tuple(
                        elts=[self._expr_to_ast(arg) for arg in args],
                        ctx=ast.Load(),
                    )
                if (
                    isinstance(fn, glm.Literal)
                    and fn.val is getattr
                    and len(args) == 2
                    and isinstance(args[1], glm.Literal)
                    and isinstance(args[1].val, str)
                    and args[1].val.isidentifier()
                ):
                    return ast.Attribute(
                        value=self._expr_to_ast(args[0]),
                        attr=args[1].val,
                        ctx=ast.Load(),
                    )
                if (
                    isinstance(fn, glm.Literal)
                    and fn.val in _REV_UNARY_OPS
                    and len(args) == 1
                    and len(kwargs) == 0
                ):
                    unary_op_cls = _REV_UNARY_OPS[fn.val]
                    return ast.UnaryOp(
                        op=unary_op_cls(),
                        operand=self._expr_to_ast(args[0]),
                    )
                keywords = [
                    ast.keyword(arg=kw.arg, value=self._expr_to_ast(kw.value))
                    for kw in kwargs
                ]
                return ast.Call(
                    func=self._expr_to_ast(fn),
                    args=[self._expr_to_ast(arg) for arg in args],
                    keywords=keywords,
                )
            case glm.Slice(lower=lower, upper=upper, step=step):
                return ast.Slice(
                    lower=self._expr_to_ast(lower) if lower != glm.Literal(None) else None,
                    upper=self._expr_to_ast(upper) if upper != glm.Literal(None) else None,
                    step=self._expr_to_ast(step) if step != glm.Literal(None) else None,
                )
            case glm.Subscript(value=val, slice=sl):
                return ast.Subscript(
                    value=self._expr_to_ast(val),
                    slice=self._slice_or_expr_to_ast(sl),
                    ctx=ast.Load(),
                )
            case glm.Compare(left=left, op=glm.Literal(val=op_fn), right=right):
                cmp_op = _REV_CMP_OPS.get(op_fn)
                if cmp_op is None:
                    raise ValueError(f"Unsupported glam compare operator: {op_fn!r}")
                return ast.Compare(
                    left=self._expr_to_ast(left),
                    ops=[cmp_op()],
                    comparators=[self._expr_to_ast(right)],
                )
            case glm.BinaryOp(left=left, op=glm.Literal(val=op_fn), right=right):
                bool_op = _REV_BOOL_OPS.get(op_fn)
                if bool_op is not None:
                    return ast.BoolOp(
                        op=bool_op(),
                        values=[self._expr_to_ast(left), self._expr_to_ast(right)],
                    )
                bin_op = _REV_BIN_OPS.get(op_fn)
                if bin_op is None:
                    raise ValueError(f"Unsupported glam binary operator: {op_fn!r}")
                return ast.BinOp(
                    left=self._expr_to_ast(left),
                    op=bin_op(),
                    right=self._expr_to_ast(right),
                )
            case _:
                raise ValueError(
                    f"Unsupported glam expression type: {type(expr).__name__}"
                )

    def _literal_to_expr(self, value: Any) -> ast.expr:
        if value is None or isinstance(
            value, str | bytes | int | float | complex | bool
        ):
            return ast.Constant(value=value)

        if callable(value):
            if getattr(builtins, getattr(value, "__name__", ""), None) is value:
                return ast.Name(id=value.__name__, ctx=ast.Load())  # type: ignore[union-attr]

            name = getattr(value, "__name__", None)
            if name is not None and name.isidentifier():
                self._extra_globals[name] = value
                return ast.Name(id=name, ctx=ast.Load())

        if isinstance(value, types.ModuleType):
            name = value.__name__
            self._extra_globals[name] = value
            return ast.Name(id=name, ctx=ast.Load())

        raise ValueError(f"Literal cannot be represented in Python AST: {value!r}")


def glam_function_to_python_ast(function: glm.Function) -> ast.FunctionDef:
    node = _GlamToPythonAST().parse_function(function)
    return ast.fix_missing_locations(node)


def glam_function_to_python_function(function: glm.Function) -> Callable:
    converter = _GlamToPythonAST()
    func_def = ast.fix_missing_locations(converter.parse_function(function))
    module_node = ast.Module(body=[func_def], type_ignores=[])
    code = compile(module_node, "<glam>", "exec")
    globals_dict: dict[str, Any] = {
        "__builtins__": builtins,
        "operator": operator,
        **converter._extra_globals,
    }
    exec(code, globals_dict)  # noqa: S102
    return globals_dict[function.name.val]


def glam_module_to_python_ast(module: glm.Module) -> ast.Module:
    node = _GlamToPythonAST().parse_module(module)
    return ast.fix_missing_locations(node)


def glam_module_to_python_functions(module: glm.Module) -> tuple[Callable, ...]:
    converter = _GlamToPythonAST()
    ast_module = ast.fix_missing_locations(converter.parse_module(module))
    code = compile(ast_module, "<glam>", "exec")
    globals_dict: dict[str, Any] = {
        "__builtins__": builtins,
        "operator": operator,
        **converter._extra_globals,
    }
    exec(code, globals_dict)  # noqa: S102
    return tuple(globals_dict[function.name.val] for function in module.functions)
