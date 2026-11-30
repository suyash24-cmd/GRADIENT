"""Dense tensor leaves with private NumPy storage."""

from collections.abc import Sequence

import numpy as np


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
        value = np.array(data, dtype=dtype, copy=True)
    except ValueError as exc:
        raise ValueError(f"Tensor requires a rectangular numeric input: {exc}") from exc
    except OverflowError as exc:
        raise ValueError(f"Tensor value cannot be converted to {dtype}: {exc}") from exc
    value.flags.writeable = False
    return value


class Tensor:
    """An owned floating-point array. Both public constructors create leaves."""

    def __init__(self, data, *, dtype=None, requires_grad=False):
        if not isinstance(requires_grad, (bool, np.bool_)):
            raise TypeError("Tensor requires_grad must be a boolean")
        self._data = _owned_data(data, dtype)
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
        return True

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
        if not self.requires_grad:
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
        replacement = self._copy_matching_array(value, "parameter replacement")
        replacement.flags.writeable = False
        self._data = replacement
        self._version += 1
