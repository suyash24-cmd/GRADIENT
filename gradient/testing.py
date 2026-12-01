"""Numerical gradient checks for smooth functions of independent float64 leaves."""

import numpy as np

from .autograd import no_grad, seed_array
from .tensor import Tensor


def gradcheck(fn, inputs, *, seed=None):
    """Compare each input coordinate's analytic VJP to a central difference.

    fn takes positional Tensors and returns one Tensor. Supply an explicit
    float64 seed for an array output. Inputs and seed are left untouched.
    """
    values = []
    for array in inputs:
        if not isinstance(array, np.ndarray) or array.dtype.type is not np.float64:
            raise TypeError("gradcheck inputs must be float64 ndarrays")
        if not np.isfinite(array).all():
            raise ValueError("gradcheck requires finite inputs")
        values.append(array.copy())

    leaves = [Tensor(a, requires_grad=True) for a in values]
    output = fn(*leaves)
    if not isinstance(output, Tensor) or output.dtype != np.float64:
        raise TypeError("gradcheck expects a float64 Tensor output")
    weights = seed_array(output, seed.numpy() if isinstance(seed, Tensor) else seed)
    if not np.isfinite(output.numpy()).all() or not np.isfinite(weights).all():
        raise ValueError("gradcheck requires finite output and seed")
    if output.requires_grad:
        output.backward(weights)

    def objective():
        with no_grad():
            y = fn(*(Tensor(a, requires_grad=True) for a in values))
        if y.shape != weights.shape or y.dtype != np.float64:
            raise ValueError("gradcheck output shape or dtype changed under perturbation")
        return np.sum(y.numpy() * weights, dtype=np.float64)

    step = np.cbrt(np.finfo(np.float64).eps)
    for slot, (a, leaf) in enumerate(zip(values, leaves, strict=True)):
        gradient = leaf.grad
        for index in np.ndindex(a.shape):
            original = a[index]
            h = step * max(1.0, abs(original))
            a[index] = original + h
            plus = objective()
            a[index] = original - h
            minus = objective()
            a[index] = original
            numerical = (plus - minus) / (2 * h)
            analytic = 0.0 if gradient is None else gradient[index]
            error = abs(analytic - numerical)
            if not np.isfinite(error) or error > 1e-8 + 1e-5 * abs(numerical):
                raise AssertionError(
                    f"gradcheck operand {slot}, index {index}: analytic={analytic}, "
                    f"numerical={numerical}, absolute error={error}, h={h}"
                )
    return True
