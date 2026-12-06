"""Validate named NumPy bit-generator states without dynamic class lookups."""

import numpy as np

_GENERATORS = {cls.__name__: cls for cls in
               (np.random.PCG64, np.random.PCG64DXSM, np.random.MT19937, np.random.Philox, np.random.SFC64)}


def keys(value, expected, name):
    if not isinstance(value, dict) or value.keys() != set(expected):
        raise ValueError(f"invalid {name} fields")


def integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"invalid {name}")
    return value


def _rng_fields(value, template):
    keys(value, template, "RNG state")
    out = {}
    for key, expected in template.items():
        v = value[key]
        if isinstance(expected, dict):
            out[key] = _rng_fields(v, expected)
        elif isinstance(expected, np.ndarray):
            if isinstance(v, np.ndarray):
                if v.shape != expected.shape or v.dtype != expected.dtype:
                    raise ValueError(f"invalid RNG array {key}")
                v = v.tolist()
            if not isinstance(v, list) or len(v) != expected.size:
                raise ValueError(f"invalid RNG array {key}")
            limit = int(np.iinfo(expected.dtype).max)
            out[key] = [integer(i, 0, limit, key) for i in v]
        elif isinstance(expected, str):
            if v != expected:
                raise ValueError("invalid RNG type")
            out[key] = v
        else:
            limits = {"has_uint32": 1, "uinteger": 2**32-1, "buffer_pos": 4, "pos": 624}
            out[key] = integer(v, 0, limits.get(key, 2**128-1), key)
    return out


def run_state(value, *, for_disk):
    keys(value, ("next_epoch", "data_fingerprint", "split_id", "config_id", "rng_states"), "run state")
    result = {"next_epoch": integer(value["next_epoch"], 0, 2**63-1, "next epoch")}
    for key in ("data_fingerprint", "split_id", "config_id"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"expected nonempty {key}")
        result[key] = value[key]
    states = value["rng_states"]
    if not isinstance(states, dict):
        raise ValueError("rng_states must map names to bit-generator states")
    result["rng_states"] = {}
    for name, state in states.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(state, dict):
            raise ValueError("invalid named RNG")
        kind = state.get("bit_generator")
        if not isinstance(kind, str) or kind not in _GENERATORS:
            raise ValueError("unsupported RNG")
        bitgen = _GENERATORS[kind](0)
        checked = _rng_fields(state, bitgen.state)
        inner = checked["state"]
        if "inc" in inner and inner["inc"] % 2 == 0:
            raise ValueError("PCG increment must be odd")
        if kind == "MT19937" and not any(inner["key"]):
            raise ValueError("invalid all-zero MT state")
        bitgen.state = checked
        result["rng_states"][name] = checked if for_disk else bitgen.state
    return result
