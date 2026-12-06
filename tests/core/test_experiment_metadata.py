from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def test_absent_optional_linux_metadata(monkeypatch):
    directory = Path(__file__).resolve().parents[2] / "experiments/phase5"
    monkeypatch.syspath_prepend(str(directory))
    spec = spec_from_file_location("phase5_run", directory/"run.py")
    run = module_from_spec(spec)
    spec.loader.exec_module(run)
    original = Path.read_text
    def unavailable(path, *args, **kwargs):
        if str(path).startswith(("/sys/", "/proc/")):
            raise FileNotFoundError(path)
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "read_text", unavailable)
    monkeypatch.delattr(run.os, "sched_getaffinity", raising=False)
    info = run.environment(False)
    assert all(info[k] is None for k in ("governor", "ram", "cpu", "cpu_affinity"))
    assert info["power"] == {} and info["numpy"]
