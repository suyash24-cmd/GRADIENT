"""Dense tensor leaves with private NumPy storage."""

from collections.abc import Sequence
from functools import partial

import numpy as np

from . import _ops, autograd


def _check_real_input(data):
    """Check before casting, so NumPy promotion cannot hide booleans in a list."""
    if isinstance(data, np.ma.MaskedArray):
        raise TypeError("Tensor does not support masked arrays")
    if isinstance(data, (np.ndarray, np.generic)):
        if data.dtype.kind not in "iuf":
            raise TypeError(f"Tensor requires real numeric data, got {data.dtype}")
    elif isinstance(data, bool):
        raise TypeError("Tensor does not accept boolean values")
    elif isinstance(data, (int, float, range)):
        return
    elif isinstance(data, Sequence) and not isinstance(data, (str, bytes, bytearray, memoryview)):
        for element in data:
            _check_real_input(element)
    else:
        raise TypeError(f"Tensor requires real numbers or numeric arrays, got {type(data).__name__}")


def _owned_data(data, dtype):
    try:
        _check_real_input(data)
    except RecursionError as exc:
        raise ValueError("Tensor needs a finite rectangular sequence") from exc

    if dtype is None:
        dtype = data.dtype if isinstance(data, (np.ndarray, np.generic)) else np.float32
    dtype = np.dtype(dtype)
    if dtype.kind != "f" or dtype.itemsize not in (4, 8):
        raise TypeError(f"Tensor dtype must be float32 or float64, got {dtype}")
    try:
        value = np.array(data, dtype=dtype.newbyteorder("="), copy=True)
    except ValueError as exc:
        raise ValueError(f"Tensor requires a rectangular numeric input: {exc}") from exc
    except OverflowError as exc:
        raise ValueError(f"Tensor value cannot be converted to {dtype}: {exc}") from exc
    value.flags.writeable = False
    return value


class Tensor:
    """An owned floating-point array. Both public constructors create leaves."""

    # NumPy must defer reflected arithmetic to Tensor, including invalid array operands.
    __array_ufunc__ = None

    def __init__(self, data, *, dtype=None, requires_grad=False):
        if not isinstance(requires_grad, (bool, np.bool_)):
            raise TypeError("Tensor requires_grad must be a boolean")
        self._data = _owned_data(data, dtype)
        self._record = None
        self._requires_grad = bool(requires_grad)
        self._grad: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self) -> np.dtype:
        return self._data.dtype

    @property
    def requires_grad(self) -> bool:
        return self._requires_grad

    @property
    def is_leaf(self) -> bool:
        return self._record is None

    @property
    def grad(self) -> np.ndarray | None:
        """Return an independent copy of the leaf gradient, if it has one."""
        return None if self._grad is None else self._grad.copy()

    def numpy(self) -> np.ndarray:
        """Export an independent, writable ndarray, preserving rank and dtype."""
        return self._data.copy(order="K")

    def item(self) -> float:
        if self.ndim != 0:
            raise ValueError(f"Tensor.item() requires shape (), got {self.shape}")
        return self._data.item()

    def zero_grad(self) -> None:
        """Clear the gradient buffer. Repeated calls leave it empty."""
        self._grad = None

    @staticmethod
    def _result(value, record=None):
        """Adopt an internal array or immutable snapshot without a public input copy."""
        tensor = Tensor.__new__(Tensor)
        tensor._data = np.asarray(value)
        tensor._data.flags.writeable = False
        tensor._record = record
        tensor._requires_grad = record is not None
        tensor._grad = None
        return tensor

    def detach(self):
        return Tensor._result(self._data)

    def backward(self, seed=None, *, retain_graph=False):
        if isinstance(seed, Tensor):
            seed = seed._data
        autograd.backward(self, seed, retain_graph)

    @staticmethod
    def _operation(name, parents, vjp):
        versions = tuple((p, p.version) for p in parents if isinstance(p, Parameter))
        return autograd.Operation(name, parents, vjp, versions)

    def _binary(self, other, op, *, reflected=False):
        if not isinstance(other, Tensor):
            if not isinstance(other, (int, float)) or isinstance(other, (bool, np.generic)):
                raise TypeError(f"{op.__name__} expects a Tensor or real Python scalar")
            other = Tensor(other, dtype=self.dtype)
        if self.dtype != other.dtype:
            raise TypeError(f"{op.__name__} expects equal dtypes, got {self.dtype} and {other.dtype}")
        left, right = (other, self) if reflected else (self, other)
        value = op(left._data, right._data)
        record = None
        if autograd.should_record(left, right):
            vjp = _ops.binary_vjp(op, left._data, right._data, value,
                                  left.requires_grad, right.requires_grad)
            record = self._operation(op.__name__, (left, right), vjp)
        return Tensor._result(value, record)

    def __add__(self, other):
        return self._binary(other, np.add)

    def __radd__(self, other):
        return self._binary(other, np.add, reflected=True)

    def __sub__(self, other):
        return self._binary(other, np.subtract)

    def __rsub__(self, other):
        return self._binary(other, np.subtract, reflected=True)

    def __mul__(self, other):
        return self._binary(other, np.multiply)

    def __rmul__(self, other):
        return self._binary(other, np.multiply, reflected=True)

    def __truediv__(self, other):
        return self._binary(other, np.divide)

    def __rtruediv__(self, other):
        return self._binary(other, np.divide, reflected=True)

    def __neg__(self):
        record = None
        if autograd.should_record(self):
            record = self._operation("negative", (self,), _ops.negative_vjp)
        return Tensor._result(-self._data, record)

    def __matmul__(self, other):
        if not isinstance(other, Tensor):
            raise TypeError("matmul expects two Tensors")
        if self.dtype != other.dtype:
            raise TypeError(f"matmul expects equal dtypes, got {self.dtype} and {other.dtype}")
        value = np.matmul(self._data, other._data)
        record = None
        if autograd.should_record(self, other):
            vjp = _ops.matmul_vjp(self._data, other._data, self.requires_grad, other.requires_grad)
            record = self._operation("matmul", (self, other), vjp)
        return Tensor._result(value, record)

    def reshape(self, shape):
        if isinstance(shape, (int, np.integer)):
            shape = (shape,)
        shape = _ops.integer_tuple(shape, "reshape")
        if any(n < -1 for n in shape):
            raise ValueError(f"reshape allows only -1 as an inferred dimension, got {shape}")
        value = self._data.reshape(shape, order="C")
        record = None
        if autograd.should_record(self):
            vjp = partial(_ops.reshape_vjp, shape=self.shape)
            record = self._operation("reshape", (self,), vjp)
        return Tensor._result(value, record)

    def permute(self, axes):
        axes = _ops.integer_tuple(axes, "permute")
        # NumPy checks length, bounds and uniqueness, including negative axes.
        value = self._data.transpose(axes)
        record = None
        if autograd.should_record(self):
            normalized = tuple(i % self.ndim for i in axes)
            inverse = tuple(np.argsort(normalized))
            record = self._operation("permute", (self,), partial(_ops.permute_vjp, inverse=inverse))
        return Tensor._result(value, record)

    def _elementwise(self, name, forward, pullback):
        value = forward(self._data)
        record = None
        if autograd.should_record(self):
            record = self._operation(name, (self,), partial(pullback, x=self._data))
        return Tensor._result(value, record)

    def exp(self):
        return self._elementwise("exp", np.exp, _ops.exp_vjp)

    def log(self):
        return self._elementwise("log", np.log, _ops.log_vjp)

    def sigmoid(self):
        return self._elementwise("sigmoid", _ops.sigmoid, _ops.sigmoid_vjp)

    def tanh(self):
        return self._elementwise("tanh", np.tanh, _ops.tanh_vjp)

    def relu(self):
        record = None
        if autograd.should_record(self):
            positive = self._data > 0
            record = self._operation("relu", (self,), partial(_ops.relu_vjp, positive=positive))
        return Tensor._result(np.maximum(self._data, 0), record)

    def _reduce(self, op, axis, keepdims):
        value, axes, divisor = _ops.reduce(self._data, op, axis, keepdims)
        record = None
        if autograd.should_record(self):
            vjp = partial(_ops.reduction_vjp, shape=self.shape, axes=axes,
                          keepdims=keepdims, divisor=divisor)
            record = self._operation(op.__name__, (self,), vjp)
        return Tensor._result(value, record)

    def sum(self, axis=None, keepdims=False):
        return self._reduce(np.sum, axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        return self._reduce(np.mean, axis, keepdims)

    def _copy_matching_array(self, value, name):
        if not isinstance(value, np.ndarray) or isinstance(value, np.ma.MaskedArray):
            raise TypeError(f"{name} must be an unmasked ndarray")
        if value.dtype != self.dtype:
            raise TypeError(f"{name} dtype must be {self.dtype}, got {value.dtype}")
        if value.shape != self.shape:
            raise ValueError(f"{name} shape must be {self.shape}, got {value.shape}")
        return np.array(value, copy=True)

    def _set_grad(self, value: np.ndarray) -> None:
        """Install a validated leaf gradient without borrowing the source buffer."""
        if not self.is_leaf or not self.requires_grad:
            raise RuntimeError("Only a tracked leaf can receive a gradient")
        self._grad = self._copy_matching_array(value, "gradient")


class Parameter(Tensor):
    """A trainable leaf with stable identity and versioned storage."""

    def __init__(self, data, *, dtype=None):
        super().__init__(data, dtype=dtype, requires_grad=True)
        self._version = 0

    @property
    def version(self) -> int:
        return self._version

    def _replace_data(self, value: np.ndarray) -> None:
        """Swap storage after validation. Each successful swap advances the version."""
        self._install_replacement(self._prepare_replacement(value))

    def _prepare_replacement(self, value: np.ndarray) -> np.ndarray:
        replacement = self._copy_matching_array(value, "parameter replacement")
        replacement.flags.writeable = False
        return replacement

    def _install_replacement(self, replacement: np.ndarray) -> None:
        """Commit an already validated, privately owned storage buffer."""
        self._data = replacement
        self._version += 1
