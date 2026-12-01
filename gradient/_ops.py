"""Array-level pullbacks and reduction shape rules."""

from functools import partial
from math import prod

import numpy as np


def sum_to_shape(g, shape, dtype=None):
    """Adjoint of broadcasting an array of the given shape."""
    if dtype is None:
        dtype = g.dtype
    if g.shape == shape:
        return g.astype(dtype, copy=False)
    padded = (1,) * (g.ndim - len(shape)) + shape
    axes = []
    for i, (original, expanded) in enumerate(zip(padded, g.shape, strict=True)):
        if original != expanded:
            if original != 1:
                raise ValueError(f"cannot reduce gradient shape {g.shape} to {shape}")
            axes.append(i)
    if axes:
        g = np.sum(g, axis=tuple(axes), keepdims=True, dtype=np.float64)
    return g.reshape(shape).astype(dtype, copy=False)


def _identity(g):
    return g


def binary_vjp(op, a, b, output, need_a, need_b):
    """Bind forward values for the requested slots, then reduce each local VJP."""
    if op is np.add:
        left, right = _identity, _identity
    elif op is np.subtract:
        left, right = _identity, np.negative
    elif op is np.multiply:
        # A slot needs a wide product only if several outputs feed one input.
        left_dtype = np.float64 if output.size > a.size else a.dtype
        right_dtype = np.float64 if output.size > b.size else b.dtype
        left = partial(np.multiply, b, dtype=left_dtype)
        right = partial(np.multiply, a, dtype=right_dtype)
    elif op is np.divide:
        left_dtype = np.float64 if output.size > a.size else a.dtype

        def left(g):
            return np.divide(g, b, dtype=left_dtype)

        def right(g):
            if a.dtype == np.float32:
                # Reconstruct the derivative from the original float32 values.
                # The public quotient may already have rounded to zero or infinity.
                work = np.asarray(np.multiply(g, a, dtype=np.float64))
                np.divide(work, b, out=work)
            else:
                # Retain float64 evaluation order and reuse the native quotient.
                work = np.asarray(np.multiply(g, output))
            np.divide(work, b, out=work)
            return np.negative(work, out=work)
    else:
        raise ValueError(f"unknown binary kernel {op}")

    left_shape, right_shape = a.shape, b.shape
    if not need_a:
        left = None
    if not need_b:
        right = None

    def vjp(g):
        return (
            sum_to_shape(left(g), left_shape, g.dtype) if left is not None else None,
            sum_to_shape(right(g), right_shape, g.dtype) if right is not None else None,
        )

    return vjp


def negative_vjp(g):
    return (-g,)


def reduction_axes(axis, ndim):
    if axis is None:
        return tuple(range(ndim))
    axes = axis if isinstance(axis, tuple) else (axis,)
    normalized = []
    for i in axes:
        if not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_)):
            raise TypeError(f"reduction axis must be an integer, got {i!r}")
        i = int(i)
        if not -ndim <= i < ndim:
            raise ValueError(f"reduction axis {i} out of bounds for rank {ndim}")
        i %= ndim
        if i in normalized:
            raise ValueError(f"duplicate reduction axis {i}")
        normalized.append(i)
    return tuple(sorted(normalized))


def reduce(data, op, axis, keepdims):
    if not isinstance(keepdims, (bool, np.bool_)):
        raise TypeError("reduction keepdims must be a boolean")
    axes = reduction_axes(axis, data.ndim)
    count = prod(data.shape[i] for i in axes)
    if op is np.mean and count == 0:
        raise ValueError(f"mean has zero reduction count for axes {axes}, shape {data.shape}")
    value = op(data, axis=axes, keepdims=keepdims, dtype=np.float64)
    divisor = count if op is np.mean else 1
    return value.astype(data.dtype, copy=False), axes, divisor


def reduction_vjp(g, *, shape, axes, keepdims, divisor):
    if not keepdims:
        g = np.expand_dims(g, axis=axes)
    if divisor != 1:
        g = (g.astype(np.float64, copy=False) / divisor).astype(g.dtype, copy=False)
    return (np.broadcast_to(g, shape),)
