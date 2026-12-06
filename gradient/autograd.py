"""First-order reverse mode for an output-owned graph of array operations."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .tensor import Parameter, Tensor


_recording = ContextVar("gradient_recording", default=True)
RELEASED = object()


@contextmanager
def no_grad():
    """Suspend operation recording in this context, including across nested calls."""
    token = _recording.set(False)
    try:
        yield
    finally:
        _recording.reset(token)


def should_record(*parents):
    return _recording.get() and any(parent.requires_grad for parent in parents)


@dataclass(frozen=True, slots=True)
class Operation:
    name: str
    parents: tuple[Tensor, ...]
    vjp: Callable[[np.ndarray], tuple]
    versions: tuple[tuple[Parameter, int], ...]


def _postorder(root, *, include_constants=False):
    """Parents before consumers, using an explicit DFS stack."""
    order = []
    visited = set()
    stack = [(root, False)]
    while stack:
        node, exiting = stack.pop()
        if exiting:
            order.append(node)
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        record = node._record
        if record is RELEASED:
            raise RuntimeError("backward reached a released graph; retain or recompute the forward")
        if record is None:
            order.append(node)
            continue
        for param, version in record.versions:
            if param.version != version:
                raise RuntimeError(
                    f"{record.name} used parameter version {version}, now {param.version} (stale graph)"
                )
        stack.append((node, True))
        for parent in reversed(record.parents):
            if include_constants or parent.requires_grad:
                stack.append((parent, False))
    return order


def seed_array(output, seed):
    if seed is None:
        if output.ndim:
            raise ValueError(f"backward needs an explicit seed for output shape {output.shape}")
        return np.ones((), dtype=output.dtype)
    if isinstance(seed, (int, float)) and not isinstance(seed, (bool, np.generic)):
        seed = np.asarray(seed, dtype=output.dtype)
    elif isinstance(seed, np.generic):
        seed = np.asarray(seed)
    return output._copy_matching_array(seed, "backward seed")


def backward(root, seed, retain_graph):
    if not root.requires_grad:
        raise RuntimeError("backward requires a tracked tensor")
    if not isinstance(retain_graph, (bool, np.bool_)):
        raise TypeError("retain_graph must be a boolean")
    adjoints = {root: seed_array(root, seed)}
    order = _postorder(root)
    staged = {}

    for node in reversed(order):
        g = adjoints.pop(node)
        record = node._record
        if record is None:
            # g belongs to this call, even when the seed or a VJP was a view.
            if node._grad is not None:
                g += node._grad
            staged[node] = g
            continue

        contributions = record.vjp(g)
        for parent, contribution in zip(record.parents, contributions, strict=True):
            if not parent.requires_grad:
                if contribution is not None:
                    raise RuntimeError(f"{record.name} returned a gradient for a constant")
                continue
            if contribution is None:
                raise RuntimeError(f"{record.name} omitted a tracked input gradient")
            if contribution.shape != parent.shape or contribution.dtype != parent.dtype:
                raise RuntimeError(
                    f"{record.name} VJP returned {contribution.shape} {contribution.dtype}, "
                    f"expected {parent.shape} {parent.dtype}"
                )
            if parent in adjoints:
                adjoints[parent] += contribution
            else:
                adjoints[parent] = np.array(contribution, copy=True)

    # All allocations, arithmetic, and validation precede the commit.
    for leaf, gradient in staged.items():
        leaf._grad = gradient
    if not retain_graph:
        for node in order:
            if node._record is not None:
                node._record = RELEASED
