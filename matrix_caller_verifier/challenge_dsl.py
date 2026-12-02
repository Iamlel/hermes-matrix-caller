"""Bounded integer expression language for the operator's secret challenge rule.

The rule is parsed by a hand-written tokenizer and recursive-descent parser into a small AST and
evaluated by a tree walker. Nothing here calls ``eval``/``exec``/``compile``, resolves attributes,
imports modules, or touches the filesystem. Only declared input names and a fixed function table
exist. Error messages never echo the rule source, so a misconfigured rule does not leak into logs.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = ["CompiledRule", "RuleError", "RuleRuntimeError", "compile_rule"]


class RuleError(ValueError):
    """The rule is not acceptable (syntax, names, or resource bounds). Never contains the source."""


class RuleRuntimeError(ArithmeticError):
    """Evaluation failed for one input (e.g. modulo by zero); verification treats it as a failure."""


#: Resource bounds. Chosen so evaluation is microseconds and no input can blow up memory/CPU.
MAX_SOURCE_CHARS = 512
MAX_NODES = 128
MAX_DEPTH = 24
MAX_ABS_VALUE = 10**18
MAX_POWMOD_EXPONENT = 10**6

_TOKEN_RE = re.compile(r"\s*(?:(\d+)|([A-Za-z_][A-Za-z0-9_]*)|(//|==|!=|<=|>=|[-+*%(),<>]))")


@dataclass(frozen=True)
class _Tok:
    kind: str  # "num" | "name" | "op" | "end"
    value: str
    pos: int


def _tokenize(source: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    pos = 0
    while pos < len(source):
        if source[pos:].strip() == "":
            break
        match = _TOKEN_RE.match(source, pos)
        if match is None or match.end() == pos:
            raise RuleError(f"unexpected character at offset {pos}")
        num, name, op = match.groups()
        if num is not None:
            tokens.append(_Tok("num", num, match.start(1)))
        elif name is not None:
            tokens.append(_Tok("name", name, match.start(2)))
        else:
            tokens.append(_Tok("op", op, match.start(3)))
        pos = match.end()
    tokens.append(_Tok("end", "", len(source)))
    return tokens


# AST: tuples keep the tree immutable and cheap. ("num", v) | ("var", name) | ("neg", x)
# | ("bin", op, l, r) | ("call", fname, args)
_Node = tuple[Any, ...]


def _digits(x: int) -> str:
    return str(abs(x))


def _digit(x: int, i: int) -> int:
    s = _digits(x)
    if i < 0 or i >= len(s):
        raise RuleRuntimeError("digit index out of range")
    return int(s[len(s) - 1 - i])  # digit(x, 0) is the ones digit


def _powmod(b: int, e: int, m: int) -> int:
    if e > MAX_POWMOD_EXPONENT:
        raise RuleRuntimeError("powmod exponent too large")
    if e < 0 or m <= 0:
        raise RuleRuntimeError("powmod needs e >= 0 and m > 0")
    return pow(b, e, m)


_FUNCS: dict[str, tuple[int, Callable[..., int]]] = {
    "digit": (2, _digit),
    "digitsum": (1, lambda x: sum(int(c) for c in _digits(x))),
    "reverse": (1, lambda x: int(_digits(x)[::-1])),
    "len": (1, lambda x: len(_digits(x))),
    "abs": (1, abs),
    "min": (2, min),
    "max": (2, max),
    "powmod": (3, _powmod),
    "if": (3, lambda c, a, b: a if c else b),
}


class _Parser:
    def __init__(self, tokens: list[_Tok], inputs: frozenset[str]) -> None:
        self.toks = tokens
        self.i = 0
        self.inputs = inputs
        self.depth = 0

    def nest(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise RuleError("rule nests too deep")

    def peek(self) -> _Tok:
        return self.toks[self.i]

    def take(self) -> _Tok:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def expect(self, op: str) -> None:
        tok = self.take()
        if tok.kind != "op" or tok.value != op:
            raise RuleError(f"expected {op!r} at offset {tok.pos}")

    def parse(self) -> _Node:
        node = self.comparison()
        if self.peek().kind != "end":
            raise RuleError(f"unexpected token at offset {self.peek().pos}")
        return node

    def comparison(self) -> _Node:
        node = self.additive()
        tok = self.peek()
        if tok.kind == "op" and tok.value in ("==", "!=", "<", "<=", ">", ">="):
            self.take()
            node = ("bin", tok.value, node, self.additive())
        return node

    def additive(self) -> _Node:
        node = self.term()
        while self.peek().kind == "op" and self.peek().value in ("+", "-"):
            node = ("bin", self.take().value, node, self.term())
        return node

    def term(self) -> _Node:
        node = self.unary()
        while self.peek().kind == "op" and self.peek().value in ("*", "//", "%"):
            node = ("bin", self.take().value, node, self.unary())
        return node

    def unary(self) -> _Node:
        if self.peek().kind == "op" and self.peek().value == "-":
            self.take()
            self.nest()
            node: _Node = ("neg", self.unary())
            self.depth -= 1
            return node
        return self.atom()

    def atom(self) -> _Node:
        tok = self.take()
        if tok.kind == "num":
            if len(tok.value) > 19 or int(tok.value) > MAX_ABS_VALUE:
                raise RuleError(f"literal too large at offset {tok.pos}")
            return ("num", int(tok.value))
        if tok.kind == "op" and tok.value == "(":
            self.nest()
            node = self.comparison()
            self.expect(")")
            self.depth -= 1
            return node
        if tok.kind == "name":
            nxt = self.peek()
            if nxt.kind == "op" and nxt.value == "(":
                return self.call(tok)
            if tok.value not in self.inputs:
                raise RuleError(f"unknown name at offset {tok.pos}")
            return ("var", tok.value)
        raise RuleError(f"unexpected token at offset {tok.pos}")

    def call(self, name_tok: _Tok) -> _Node:
        spec = _FUNCS.get(name_tok.value)
        if spec is None:
            raise RuleError(f"unknown function at offset {name_tok.pos}")
        self.expect("(")
        self.nest()
        args: list[_Node] = [self.comparison()]
        while self.peek().kind == "op" and self.peek().value == ",":
            self.take()
            args.append(self.comparison())
        self.expect(")")
        self.depth -= 1
        if len(args) != spec[0]:
            raise RuleError(f"wrong argument count at offset {name_tok.pos}")
        return ("call", name_tok.value, tuple(args))


_CMP: dict[str, Callable[[int, int], bool]] = {
    "==": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
}


def _bounded(value: int) -> int:
    if abs(value) > MAX_ABS_VALUE:
        raise RuleRuntimeError("intermediate value out of range")
    return value


def _count_nodes(node: _Node) -> int:
    kind = node[0]
    if kind in ("num", "var"):
        return 1
    if kind == "neg":
        return 1 + _count_nodes(node[1])
    if kind == "bin":
        return 1 + _count_nodes(node[2]) + _count_nodes(node[3])
    return 1 + sum(_count_nodes(a) for a in node[2])


def _eval(node: _Node, env: Mapping[str, int]) -> int:
    return _bounded(_eval_raw(node, env))


def _eval_raw(node: _Node, env: Mapping[str, int]) -> int:
    kind = node[0]
    if kind == "num":
        return int(node[1])
    if kind == "var":
        return int(env[str(node[1])])
    if kind == "neg":
        return -_eval(node[1], env)
    if kind == "bin":
        op, left, right = str(node[1]), node[2], node[3]
        a, b = _eval(left, env), _eval(right, env)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op in ("//", "%"):
            if b == 0:
                raise RuleRuntimeError("division by zero")
            return a // b if op == "//" else a % b
        return int(_CMP[op](a, b))
    if kind == "call":
        fname, args = str(node[1]), node[2]
        if fname == "if":  # lazy: only the chosen branch is evaluated
            c, x, y = args
            return _eval(x if _eval(c, env) else y, env)
        values = [_eval(arg, env) for arg in args]
        return int(_FUNCS[fname][1](*values))
    raise RuleError("corrupt rule")  # unreachable for parser-built trees


class CompiledRule:
    """A validated rule. ``repr`` never reveals the source or the AST."""

    __slots__ = ("_inputs", "_tree")

    def __init__(self, tree: _Node, inputs: tuple[str, ...]) -> None:
        self._tree = tree
        self._inputs = inputs

    @property
    def inputs(self) -> tuple[str, ...]:
        return self._inputs

    def evaluate(self, values: Mapping[str, int]) -> int:
        if set(values) != set(self._inputs):
            raise RuleRuntimeError("input names do not match the rule")
        return _eval(self._tree, values)

    def __repr__(self) -> str:
        return "CompiledRule(<redacted>)"


def compile_rule(source: str, *, inputs: Sequence[str]) -> CompiledRule:
    if not isinstance(source, str) or not source.strip():
        raise RuleError("rule is empty")
    if len(source) > MAX_SOURCE_CHARS:
        raise RuleError("rule is too long")
    names = tuple(inputs)
    tree = _Parser(_tokenize(source), frozenset(names)).parse()
    if _count_nodes(tree) > MAX_NODES:
        raise RuleError("rule has too many nodes")
    return CompiledRule(tree, names)
