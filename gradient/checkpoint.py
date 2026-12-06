"""Version 1 numeric NPZ checkpoints for inference and epoch-boundary resume."""

import numpy as np

from . import _checkpoint_io as io, optim
from ._checkpoint_rng import integer, keys, run_state as _run_state
from .nn import Module, Parameter

__all__ = ["save", "load"]

_TYPES = {"SGD": optim.SGD, "Adam": optim.Adam, "AdamW": optim.AdamW}
_HYPER = {"SGD": {"lr", "momentum"}, "Adam": {"lr", "betas", "eps"},
          "AdamW": {"lr", "betas", "eps", "weight_decay"}}


def _model(model):
    if not isinstance(model, Module):
        raise TypeError("checkpoint expects an nn.Module")
    nodes = list(model._walk())
    names = {id(node): path for path, node in nodes}
    modules = {}
    for path, node in nodes:
        if isinstance(node, Module):
            # A shared child has one definition and multiple incoming edges. This
            # describes its descendants at every alias without expanding a DAG.
            members = [[local, "parameter" if isinstance(child, Parameter) else "module", names[id(child)]]
                       for local, child in node._members.items()]
            modules[path] = {"type": f"{type(node).__module__}.{type(node).__qualname__}", "members": members}
    params = dict(sorted(model.named_parameters()))
    slots = {name: f"p{i}" for i, name in enumerate(params)}
    records = {n: {"array": slots[n], "shape": list(p.shape), "dtype": p.dtype.str} for n, p in params.items()}
    return params, slots, {"parameters": records, "modules": modules}


def _spec(optimizer, params):
    if type(optimizer) not in _TYPES.values():
        raise TypeError("unsupported checkpoint optimizer")
    kind = type(optimizer).__name__
    names = {id(p): n for n, p in params.items()}
    if any(id(p) not in names for p in optimizer._params):
        raise ValueError("optimizer has a parameter outside the model")
    members = sorted(names[id(p)] for p in optimizer._params)
    hp = {"lr": optimizer._lr}
    if kind == "SGD":
        hp["momentum"] = optimizer._momentum
    else:
        hp.update(betas=[optimizer._beta1, optimizer._beta2], eps=optimizer._eps)
        if kind == "AdamW":
            hp["weight_decay"] = optimizer._decay
    return {"type": kind, "hyperparameters": hp, "members": members}


def _buffers(spec):
    if spec["type"] == "SGD":
        return ("momentum_buffer",) if spec["hyperparameters"]["momentum"] else ()
    return ("exp_avg", "exp_avg_sq")


def _finite(array, key):
    if not np.isfinite(array).all():
        raise ValueError(f"nonfinite checkpoint array {key}")
    if key == "exp_avg_sq" and np.any(array < 0):
        raise ValueError("negative second moment")
    return array


def save(path, model, *, optimizer=None, run_state=None):
    """Atomically replace path. Training saves require cleared model gradients."""
    params, slots, topology = _model(model)
    if (optimizer is None) != (run_state is None):
        raise ValueError("training checkpoints require both optimizer and run_state")
    arrays = {slots[n]: _finite(p._data, "weight") for n, p in params.items()}
    manifest = {"format": "GRADIENT", "version": 1, "model": topology, "optimizer": None, "run_state": None}
    if optimizer is not None:
        if any(p._grad is not None for p in params.values()):
            raise ValueError("epoch-boundary save requires cleared gradients")
        manifest["run_state"] = _run_state(run_state, for_disk=True)
        spec = _spec(optimizer, params)
        buffers = _buffers(spec)
        entries = {}
        for name in spec["members"]:
            p = params[name]
            state = optimizer._state.get(id(p))
            entries[name] = None
            if state is None:
                continue
            if not buffers:
                raise ValueError("unexpected state for plain SGD")
            scalar = {} if spec["type"] == "SGD" else {"step": integer(state.get("step"), 1, 2**63-1, "step")}
            keys(state, (*buffers, *scalar), "optimizer state")
            entries[name] = scalar
            for k in buffers:
                v = state[k]
                if not isinstance(v, np.ndarray) or v.dtype != p.dtype or v.shape != p.shape:
                    raise ValueError(f"invalid {k} for {name}")
                arrays[slots[name] + "_" + k] = _finite(v, k)
        manifest["optimizer"] = dict(spec, state=entries)
    io.atomic_write(path, manifest, arrays)


def _optimizer_state(archive, meta, optimizer, params, slots, used):
    keys(meta, ("type", "hyperparameters", "members", "state"), "optimizer")
    kind, members, hp = meta["type"], meta["members"], meta["hyperparameters"]
    if not isinstance(kind, str) or kind not in _TYPES:
        raise ValueError("unsupported optimizer type")
    keys(hp, _HYPER[kind], "hyperparameter")
    if not isinstance(members, list) or not members or any(not isinstance(n, str) or n not in params for n in members):
        raise ValueError("invalid optimizer membership")
    # Even inference-only readers validate the complete saved training profile.
    candidate = optimizer if optimizer is not None else _TYPES[kind]([params[n] for n in members], **hp)
    spec = _spec(candidate, params)
    if io.encode(spec) != io.encode({k: meta[k] for k in spec}):
        raise ValueError("incompatible optimizer configuration or membership")
    entries = meta["state"]
    keys(entries, members, "state membership")
    buffers = _buffers(spec)
    staged = {}
    for name, entry in entries.items():
        if entry is None:
            continue
        if not buffers:
            raise ValueError("unexpected state for plain SGD")
        keys(entry, () if kind == "SGD" else ("step",), "optimizer counter")
        state = {}
        if kind != "SGD":
            state["step"] = integer(entry["step"], 1, 2**63-1, "step")
        p = params[name]
        for k in buffers:
            key = slots[name] + "_" + k
            state[k] = _finite(io.array(archive, key, p.dtype, p.shape), k)
            used.add(key)
        staged[id(p)] = state
    return staged


def load(path, model, *, optimizer=None):
    """Restore a compatible model, optionally its optimizer. Return the saved run state."""
    params, slots, expected = _model(model)
    with io.open_archive(path) as archive:
        meta = io.decode(io.array(archive, "manifest", np.dtype("uint8")).tobytes())
        keys(meta, ("format", "version", "model", "optimizer", "run_state"), "manifest")
        if meta["format"] != "GRADIENT" or type(meta["version"]) is not int or meta["version"] != 1:
            raise ValueError("unsupported checkpoint format or version")
        if io.encode(meta["model"]) != io.encode(expected):
            raise ValueError("incompatible model topology, shapes or dtypes")
        used = {"manifest", *slots.values()}
        training = meta["optimizer"] is not None
        if training != (meta["run_state"] is not None) or (optimizer is not None and not training):
            raise ValueError("incompatible checkpoint mode")
        restored = _run_state(meta["run_state"], for_disk=False) if training else None
        state = _optimizer_state(archive, meta["optimizer"], optimizer, params, slots, used) if training else None
        if set(archive.namelist()) != {k + ".npy" for k in used}:
            raise ValueError("missing or unexpected checkpoint arrays")
        weights = [(p, _finite(io.array(archive, slots[n], p.dtype, p.shape), "weight")) for n, p in params.items()]
    previous = [(p, p._data, p._grad, p.version) for p, _ in weights]
    old_state = optimizer._state if optimizer is not None else None
    try:
        for p, value in weights:
            p._install_replacement(value)
            p.zero_grad()
        if optimizer is not None:
            optimizer._state = state
    except BaseException:
        # Keep old storage references until commit finishes, including when a
        # custom Parameter's reset hook raises after an earlier leaf changed.
        for p, storage, grad, version in previous:
            p._data, p._grad, p._version = storage, grad, version
        if optimizer is not None:
            optimizer._state = old_state
        raise
    return restored
