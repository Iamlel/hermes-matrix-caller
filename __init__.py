"""Hermes plugin entrypoint for hermes-matrix-caller."""

from __future__ import annotations

if __package__:
    from .matrix_caller.plugin import register
else:
    from matrix_caller.plugin import register

__all__ = ["register"]
