"""First-order CPU optimizers with transactional, versioned parameter updates."""

from math import isfinite, sqrt
from numbers import Real

import numpy as np

from .tensor import Parameter

__all__ = ["SGD", "Adam", "AdamW"]


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _unit_interval(value, name):
    value = _number(value, name)
    if not 0 <= value < 1:
        raise ValueError(f"{name} must be in [0, 1)")
    return value


def _store(value, dtype):
    """Freeze a newly computed buffer, checking its destination precision."""
    array = np.asarray(value, dtype=dtype)
    if not np.isfinite(array).all():
        raise FloatingPointError("nonfinite optimizer weight or state")
    array.flags.writeable = False
    return array


class _Optimizer:
    def __init__(self, params, lr):
        self._lr = _number(lr, "lr")
        if self._lr <= 0:
            raise ValueError("lr must be positive")
        members = {}
        for p in params:
            if not isinstance(p, Parameter):
                raise TypeError("optimizers require Parameter instances")
            members[id(p)] = p
        if not members:
            raise ValueError("optimizer requires at least one parameter")
        self._params = tuple(members.values())
        self._state = {}

    @property
    def state(self):
        """Independent snapshots of state for parameters that have used it."""
        return {p: {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in self._state[id(p)].items()}
                for p in self._params if id(p) in self._state}

    def zero_grad(self):
        for p in self._params:
            p.zero_grad()

    def step(self):
        next_state = self._state.copy()
        replacements = []
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for p in self._params:
                g = p._grad
                if g is None:
                    continue
                if not isinstance(g, np.ndarray) or isinstance(g, np.ma.MaskedArray) or g.dtype != p.dtype:
                    raise TypeError("optimizer gradient requires an ndarray of the parameter dtype")
                if g.shape != p.shape:
                    raise ValueError("gradient and parameter shapes must match")
                if not np.isfinite(g).all():
                    raise FloatingPointError("nonfinite optimizer gradient")
                w = p._data.astype(np.float64, copy=False)
                grad = g.astype(np.float64, copy=False)
                new_w, state = self._update(w, grad, p.dtype, self._state.get(id(p), {}))
                replacements.append((p, _store(new_w, p.dtype)))
                if state:
                    next_state[id(p)] = state
        for p, storage in replacements:
            p._install_replacement(storage)
        self._state = next_state


class SGD(_Optimizer):
    """SGD with optional heavy-ball momentum."""

    def __init__(self, params, *, lr, momentum=0):
        self._momentum = _unit_interval(momentum, "momentum")
        super().__init__(params, lr)

    def _update(self, w, g, dtype, state):
        if self._momentum == 0:
            return w - self._lr * g, {}
        old = state.get("momentum_buffer", 0.)
        velocity = np.multiply(old, self._momentum, dtype=np.float64) + g
        return w - self._lr * velocity, {"momentum_buffer": _store(velocity, dtype)}


class Adam(_Optimizer):
    """Adam with per-parameter steps and epsilon outside the square root."""

    def __init__(self, params, *, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        beta1, beta2 = betas
        self._beta1 = _unit_interval(beta1, "beta1")
        self._beta2 = _unit_interval(beta2, "beta2")
        self._eps = _number(eps, "eps")
        if self._eps <= 0:
            raise ValueError("eps must be positive")
        self._decay = 0.
        super().__init__(params, lr)

    def _update(self, w, g, dtype, state):
        t = state.get("step", 0) + 1
        b1, b2 = self._beta1, self._beta2
        m = np.multiply(state.get("exp_avg", 0.), b1, dtype=np.float64) + (1 - b1) * g
        # Weight the square before the second multiply. g*g may overflow first.
        v = np.multiply(state.get("exp_avg_sq", 0.), b2, dtype=np.float64) + ((1 - b2) * g) * g
        direction = (m / (1 - b1**t)) / (np.sqrt(v) / sqrt(1 - b2**t) + self._eps)
        new_w = (1 - self._lr * self._decay) * w - self._lr * direction
        return new_w, {"step": t, "exp_avg": _store(m, dtype), "exp_avg_sq": _store(v, dtype)}


class AdamW(Adam):
    """Adam with decoupled multiplicative weight decay."""

    def __init__(self, params, *, lr=0.001, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self._decay = _number(weight_decay, "weight_decay")
        if self._decay < 0:
            raise ValueError("weight_decay must be nonnegative")
