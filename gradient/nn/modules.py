"""Explicit module registration and layers built from Tensor operations."""

from collections.abc import Mapping
from math import sqrt

import numpy as np

from ..tensor import Parameter, Tensor


class Module:
    """Override forward and explicitly register the parameters and children it uses."""

    def __init__(self):
        self._members = {}

    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__} must define forward")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def __getattr__(self, name):
        members = vars(self).get("_members", {})
        if name in members:
            return members[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name in vars(self).get("_members", ()):
            raise AttributeError(f"cannot rebind registered name {name!r}")
        super().__setattr__(name, value)

    def _check_name(self, name):
        if not isinstance(name, str):
            raise TypeError("registered name must be a string")
        if not name or "." in name:
            raise ValueError("registered name must be nonempty and cannot contain a dot")
        if hasattr(self, name):
            raise ValueError(f"name {name!r} is already in use")

    def register_parameter(self, name, parameter):
        self._check_name(name)
        if not isinstance(parameter, Parameter):
            raise TypeError("register_parameter expects a Parameter")
        self._members[name] = parameter

    def add_module(self, name, module):
        self._check_name(name)
        if not isinstance(module, Module):
            raise TypeError("add_module expects a Module")
        if any(node is self for _, node in module._walk()):
            raise ValueError("adding this child would create a module cycle")
        self._members[name] = module

    def _walk(self):
        """Visit each identity at its first depth-first path, in registration order."""
        pending = [("", self)]
        seen = set()
        while pending:
            path, node = pending.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            yield path, node
            if isinstance(node, Module):
                for name, child in reversed(node._members.items()):
                    pending.append((f"{path}.{name}" if path else name, child))

    def named_parameters(self):
        for path, node in self._walk():
            if isinstance(node, Parameter):
                yield path, node

    def parameters(self):
        for _, parameter in self.named_parameters():
            yield parameter

    def state_dict(self):
        """Export a writable copy for each canonical parameter name."""
        return {name: parameter.numpy() for name, parameter in self.named_parameters()}

    def load_state_dict(self, state):
        """Validate and copy the entire mapping before changing any live parameter."""
        if not isinstance(state, Mapping):
            raise TypeError("state must map canonical parameter names to ndarrays")
        params = dict(self.named_parameters())
        if params.keys() != state.keys():
            missing = params.keys() - state.keys()
            extra = state.keys() - params.keys()
            raise ValueError(f"state keys differ: missing {missing!r}, unexpected {extra!r}")
        staged = [(p, p._prepare_replacement(state[name])) for name, p in params.items()]
        for parameter, storage in staged:
            parameter._install_replacement(storage)
            parameter.zero_grad()


def _fan_size(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer")
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return int(value)


class Linear(Module):
    """Apply a weight matrix (out_features, in_features) along the last axis."""

    def __init__(self, in_features, out_features, *, rng, dtype=np.float32, bias=True, init="xavier"):
        super().__init__()
        self.in_features = _fan_size(in_features, "in_features")
        self.out_features = _fan_size(out_features, "out_features")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        if not isinstance(bias, (bool, np.bool_)):
            raise TypeError("bias must be boolean")
        if dtype is None or np.dtype(dtype).newbyteorder("=") not in (np.float32, np.float64):
            raise TypeError("Linear dtype must be float32 or float64")
        if not isinstance(init, str):
            raise TypeError("init must be a string")
        shape = (self.out_features, self.in_features)
        if init == "xavier":
            bound = sqrt(6 / (self.in_features + self.out_features))
            weights = rng.uniform(-bound, bound, size=shape)
        elif init == "he":
            weights = rng.normal(0, sqrt(2 / self.in_features), size=shape)
        else:
            raise ValueError("init must be 'xavier' or 'he'")
        self.register_parameter("weight", Parameter(weights, dtype=dtype))
        if bias:
            self.register_parameter("bias", Parameter(np.zeros(self.out_features, dtype=dtype)))
        else:
            self.bias = None

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("Linear expects a Tensor")
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(f"Linear expects a final dimension of {self.in_features}, got {x.shape}")
        y = x @ self.weight.permute((1, 0))
        return y if self.bias is None else y + self.bias


class Sequential(Module):
    """Call each registered child in order. An empty sequence is the identity."""

    def __init__(self, *modules):
        super().__init__()
        for index, module in enumerate(modules):
            self.add_module(str(index), module)

    def forward(self, x):
        for child in self._members.values():
            if isinstance(child, Module):
                x = child(x)
        return x


class ReLU(Module):
    """Elementwise rectified linear activation with zero slope at zero."""

    def forward(self, x):
        if not isinstance(x, Tensor):
            raise TypeError("ReLU expects a Tensor")
        return x.relu()
