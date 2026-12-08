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


_MATMUL_PACK_THRESHOLD = 8 * 1024**2


def _independent_batch_vjp(left, right, left_axes, batch_rank, need_a, need_b):
    """Fuse disjoint batch reductions into wide GEMMs without a raw adjoint per batch pair."""
    ls, rs = left.shape, right.shape
    k = ls[-1]
    # Pack G as (left batches × rows, right batches × columns).
    right_axes = tuple(i for i in range(batch_rank) if i not in left_axes)
    axes = left_axes + (batch_rank,) + right_axes + (batch_rank + 1,)
    rows, cols = prod(ls[:-1]), prod(rs[:-2]) * rs[-1]
    a = left if need_b else None
    bt = right.swapaxes(-1, -2) if need_a else None

    def vjp(g):
        packed = np.asarray(g.transpose(axes), dtype=np.float64, order="C").reshape(rows, cols)
        da = db = None
        if bt is not None:
            weights = np.asarray(bt, dtype=np.float64, order="C").reshape(cols, k)
            da = (packed @ weights).reshape(ls).astype(g.dtype)
        if a is not None:
            inputs = np.asarray(a, dtype=np.float64, order="C").reshape(rows, k)
            dw = (packed.T @ inputs).reshape(rs[:-2] + (rs[-1], k))
            db = dw.swapaxes(-1, -2).astype(g.dtype)
        return da, db

    return vjp


def matmul_vjp(a, b, need_a, need_b):
    """Undo vector promotion and batch broadcasting after each wide contraction."""
    left = a[None, :] if a.ndim == 1 else a
    right = b[:, None] if b.ndim == 1 else b
    ls, rs = left.shape, right.shape
    original_left, original_right = a.shape, b.shape
    batch = np.broadcast_shapes(ls[:-2], rs[:-2])
    full_shape = batch + (ls[-2], rs[-1])
    if len(batch) >= 2 and a.dtype == np.float32 and all(full_shape):
        raw_bytes = 8 * prod(batch) * ls[-1] * max(ls[-2] if need_a else 0, rs[-1] if need_b else 0)
        if raw_bytes >= _MATMUL_PACK_THRESHOLD:
            ab = (1,) * (len(batch) + 2 - len(ls)) + ls[:-2]
            bb = (1,) * (len(batch) + 2 - len(rs)) + rs[:-2]
            left_axes = tuple(i for i, extent in enumerate(ab) if extent > 1)
            if left_axes and any(n > 1 for n in bb) and all(bb[i] == 1 for i in left_axes):
                return _independent_batch_vjp(left, right, left_axes, len(batch), need_a, need_b)
    # Save unexpanded, immutable inputs only for the slots that need them.
    bt = right.swapaxes(-1, -2) if need_a else None
    at = left.swapaxes(-1, -2) if need_b else None

    def vjp(g):
        upstream = g.reshape(full_shape).astype(np.float64, copy=False)
        da = db = None
        if bt is not None:
            raw = upstream @ bt.astype(np.float64, copy=False)
            da = sum_to_shape(raw, ls, g.dtype).reshape(original_left)
            del raw
        if at is not None:
            raw = at.astype(np.float64, copy=False) @ upstream
            db = sum_to_shape(raw, rs, g.dtype).reshape(original_right)
        return da, db

    return vjp


def integer_tuple(values, name):
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{name} requires a tuple or list of integers")
    if any(not isinstance(v, (int, np.integer)) or isinstance(v, (bool, np.bool_)) for v in values):
        raise TypeError(f"{name} requires integer dimensions or axes")
    return tuple(map(int, values))


def reshape_vjp(g, *, shape):
    return (g.reshape(shape, order="C"),)


def permute_vjp(g, *, inverse):
    return (g.transpose(inverse),)


def sigmoid(x):
    # Both branches use an exponential with a nonpositive argument.
    q = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + q), q / (1 + q))


def exp_vjp(g, x):
    # Distribute the exponent over four products. For example, exp(1000)
    # overflows float64, while a tiny seed times exp(1000) can still fit.
    exponent = np.multiply(x, 0.25, dtype=np.float64)
    exponent = np.where((g == 0) & np.isfinite(x), 0.0, exponent)
    factor = np.exp(exponent)
    dx = np.asarray(g * factor)
    for _ in range(3):
        np.multiply(dx, factor, out=dx)
    return (dx.astype(g.dtype, copy=False),)


def log_vjp(g, x):
    return (g / x,)


def relu_vjp(g, positive):
    return (g * positive,)


def sigmoid_vjp(g, x):
    # The square root of the derivative retains range in both tails.
    t = np.exp(-0.5 * np.abs(x.astype(np.float64, copy=False)))
    root = t / (1 + t * t)
    return (((g * root) * root).astype(g.dtype, copy=False),)


def tanh_vjp(g, x):
    t = np.exp(-np.abs(x), dtype=np.float64)
    root = (2 * t) / (1 + t * t)
    return (((g * root) * root).astype(g.dtype, copy=False),)
