"""A tiny, side-effect free expression evaluator for cognitive components.

Organisms may invent new processors, rules and conditions. Running arbitrary
Python from an organism is forbidden (see the v0.2 security notes), so instead
of ``eval`` we parse an arithmetic/boolean expression and evaluate it against a
whitelist of AST nodes. No attribute access, no calls except a fixed set of
pure numeric helpers, bounded length, bounded depth.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Dict, Optional

__all__ = ["SafeExpressionError", "SafeExpression"]


class SafeExpressionError(ValueError):
    """The expression is malformed or uses a forbidden construct."""


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}

_ALLOWED_FUNCTIONS = {
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "clamp": lambda v, lo, hi: max(lo, min(hi, v)),
    "sign": lambda v: 1.0 if v > 0 else (-1.0 if v < 0 else 0.0),
    "sqrt": lambda v: math.sqrt(max(0.0, float(v))),
    "tanh": math.tanh,
    "sin": math.sin,
    "cos": math.cos,
    "log": lambda v: math.log(max(1e-9, float(v))),
}

_MAX_NODES = 256


class SafeExpression:
    """Parse once, evaluate many times against a flat variable dictionary."""

    def __init__(self, source: str, max_length: int = 500, max_depth: int = 32) -> None:
        if not isinstance(source, str):
            raise SafeExpressionError("expression must be a string")
        source = source.strip()
        if not source:
            raise SafeExpressionError("empty expression")
        if len(source) > int(max_length):
            raise SafeExpressionError("expression longer than %d characters" % max_length)
        self.source = source
        self.names = set()
        self.max_depth = max(1, int(max_depth))
        try:
            tree = ast.parse(source, mode="eval")
        except SyntaxError as exc:  # pragma: no cover - message only
            raise SafeExpressionError("syntax error: %s" % exc.msg) from exc
        nodes = list(ast.walk(tree))
        if len(nodes) > _MAX_NODES:
            raise SafeExpressionError("expression has too many nodes")
        self._check(tree.body, 1)
        self._tree = tree

    # ------------------------------------------------------------------ check
    def _check(self, node: ast.AST, depth: int) -> None:
        if depth > self.max_depth:
            raise SafeExpressionError("expression nested too deeply")
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, bool)):
                raise SafeExpressionError("only numeric constants are allowed")
            return
        if isinstance(node, ast.Name):
            if not node.id.isidentifier():
                raise SafeExpressionError("invalid variable name")
            self.names.add(node.id)
            return
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _BIN_OPS:
                raise SafeExpressionError("operator not allowed")
            self._check(node.left, depth + 1)
            self._check(node.right, depth + 1)
            return
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY_OPS:
                raise SafeExpressionError("unary operator not allowed")
            self._check(node.operand, depth + 1)
            return
        if isinstance(node, ast.BoolOp):
            if not isinstance(node.op, (ast.And, ast.Or)):
                raise SafeExpressionError("boolean operator not allowed")
            for value in node.values:
                self._check(value, depth + 1)
            return
        if isinstance(node, ast.Compare):
            if any(type(op) not in _CMP_OPS for op in node.ops):
                raise SafeExpressionError("comparison not allowed")
            self._check(node.left, depth + 1)
            for comparator in node.comparators:
                self._check(comparator, depth + 1)
            return
        if isinstance(node, ast.IfExp):
            self._check(node.test, depth + 1)
            self._check(node.body, depth + 1)
            self._check(node.orelse, depth + 1)
            return
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
                raise SafeExpressionError("function not allowed")
            if node.keywords:
                raise SafeExpressionError("keyword arguments are not allowed")
            if len(node.args) > 3:
                raise SafeExpressionError("too many arguments")
            for arg in node.args:
                self._check(arg, depth + 1)
            return
        raise SafeExpressionError("construct not allowed: %s" % type(node).__name__)

    # --------------------------------------------------------------- evaluate
    def evaluate(self, variables: Optional[Dict[str, float]] = None) -> float:
        variables = variables or {}
        try:
            return float(self._eval(self._tree.body, variables))
        except (ZeroDivisionError, OverflowError, ValueError, TypeError):
            return 0.0

    def _eval(self, node: ast.AST, variables: Dict[str, float]) -> Any:
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return float(variables.get(node.id, 0.0))
        if isinstance(node, ast.BinOp):
            left = self._eval(node.left, variables)
            right = self._eval(node.right, variables)
            if isinstance(node.op, ast.Pow):
                if abs(right) > 16 or abs(left) > 1e6:
                    return 0.0
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp):
            operand = self._eval(node.operand, variables)
            if isinstance(node.op, ast.Not):
                return 0.0 if operand else 1.0
            return _UNARY_OPS[type(node.op)](operand)
        if isinstance(node, ast.BoolOp):
            values = [self._eval(value, variables) for value in node.values]
            if isinstance(node.op, ast.And):
                return 1.0 if all(values) else 0.0
            return 1.0 if any(values) else 0.0
        if isinstance(node, ast.Compare):
            left = self._eval(node.left, variables)
            for op, comparator in zip(node.ops, node.comparators):
                right = self._eval(comparator, variables)
                if not _CMP_OPS[type(op)](left, right):
                    return 0.0
                left = right
            return 1.0
        if isinstance(node, ast.IfExp):
            return self._eval(node.body, variables) if self._eval(node.test, variables) else self._eval(node.orelse, variables)
        if isinstance(node, ast.Call):
            func = _ALLOWED_FUNCTIONS[node.func.id]
            args = [self._eval(arg, variables) for arg in node.args]
            return float(func(*args))
        return 0.0

    @classmethod
    def try_compile(cls, source: str, max_length: int = 500, max_depth: int = 32) -> Optional["SafeExpression"]:
        try:
            return cls(source, max_length=max_length, max_depth=max_depth)
        except SafeExpressionError:
            return None
