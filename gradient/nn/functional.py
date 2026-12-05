"""Class-last cross-entropy and elementwise mean squared error."""

import numpy as np

from .. import autograd
from ..tensor import Tensor


def _reduce_losses(losses, reduction, dtype):
    if not isinstance(reduction, str):
        raise TypeError("loss reduction must be a string")
    if reduction == "sum":
        losses = losses.sum()
    elif reduction == "mean":
        if losses.size == 0:
            raise ValueError("mean loss requires a nonempty reduction")
        losses = losses.mean()
    elif reduction != "none":
        raise ValueError(f"unknown loss reduction {reduction!r}")
    return losses.astype(dtype, copy=False)


def _check_integer_labels(labels):
    if isinstance(labels, (list, tuple)):
        for item in labels:
            _check_integer_labels(item)
    elif isinstance(labels, (np.ndarray, np.generic)):
        if labels.dtype.kind not in "iu" or isinstance(labels, np.ma.MaskedArray):
            raise TypeError("cross_entropy labels must be unmasked integers")
    elif not isinstance(labels, int) or isinstance(labels, bool):
        raise TypeError("cross_entropy labels must be integers")


def cross_entropy(logits, labels, reduction="mean"):
    """Compute negative log probability of each target class along the last axis."""
    if not isinstance(logits, Tensor):
        raise TypeError("cross_entropy expects Tensor logits")
    if logits.ndim == 0 or logits.shape[-1] == 0:
        raise ValueError(f"cross_entropy requires a nonempty class axis, got {logits.shape}")
    if not np.isfinite(logits._data).all():
        raise ValueError("cross_entropy requires finite logits")
    _check_integer_labels(labels)
    indices = np.asarray(labels)
    if indices.shape != logits.shape[:-1]:
        raise ValueError(f"label shape {indices.shape} must match {logits.shape[:-1]}")
    classes = logits.shape[-1]
    if np.any(indices < 0) or np.any(indices >= classes):
        raise ValueError(f"target index outside [0, {classes})")
    indices = np.array(indices, dtype=np.intp, copy=True).reshape(-1)
    indices.flags.writeable = False

    rows = logits._data.reshape(-1, classes)
    row = np.arange(indices.size)
    maxima = rows.argmax(axis=1)
    work = np.subtract(rows, rows[row, maxima][:, None], dtype=np.float64)
    target = work[row, indices]
    np.exp(work, out=work)
    # Isolate one maximum so log1p also retains small confident-class losses.
    work[row, maxima] = 0
    tail = work.sum(axis=1)
    shape = logits.shape
    losses = (np.log1p(tail) - target).reshape(shape[:-1])
    value = _reduce_losses(losses, reduction, logits.dtype)
    record = None
    if autograd.should_record(logits):
        work[row, maxima] = 1
        work /= (1 + tail[:, None])
        work.flags.writeable = False

        def vjp(g):
            dx = work.copy()
            # At a confident correct prediction, p_target can round to exactly 1.
            dx[row, indices] = 0
            dx[row, indices] = -dx.sum(axis=1)
            weight = g.astype(np.float64, copy=False)
            if reduction == "mean":
                weight = weight / indices.size
            dx *= weight.reshape(-1, 1)
            return (dx.reshape(shape).astype(g.dtype, copy=False),)

        record = Tensor._operation("cross_entropy", (logits,), vjp)
    return Tensor._result(value, record)


def mse_loss(prediction, target, reduction="mean"):
    """Squared residuals with no broadcasting between the two operands."""
    if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
        raise TypeError("mse_loss expects two Tensors")
    if prediction.dtype != target.dtype:
        raise TypeError(f"mse_loss expects equal dtypes, got {prediction.dtype} and {target.dtype}")
    if prediction.shape != target.shape:
        raise ValueError(f"mse_loss expects equal shapes, got {prediction.shape} and {target.shape}")
    residual = np.subtract(prediction._data, target._data, dtype=np.float64)
    value = _reduce_losses(np.square(residual), reduction, prediction.dtype)
    record = None
    if autograd.should_record(prediction, target):
        need_pred, need_target = prediction.requires_grad, target.requires_grad
        residual.flags.writeable = False

        def vjp(g):
            weight = g.astype(np.float64, copy=False)
            if reduction == "mean":
                weight = weight / residual.size
            dx = ((residual * weight) * 2).astype(g.dtype, copy=False)
            return dx if need_pred else None, -dx if need_target else None

        record = Tensor._operation("mse_loss", (prediction, target), vjp)
    return Tensor._result(value, record)
