# Contributing

Describe a change with a minimal failing case and its expected shape, dtype or numerical result. Use seeded fixtures and preserve the distinction between framework tests and independent review. Changes to a kernel should cover both operand positions, nonuniform seeds, broadcasting and retained graphs when applicable.

Use CPython 3.14.10, NumPy 2.5.5 and pytest 9.2.0. Run `python -m pytest tests/core studio/tests` and `python -m doctest docs/architecture.md`. For numerical changes compare the installed wheel with native CPU PyTorch. Include the commands and actual results in the pull request. Large experiment caches belong in separate archives. [Engineering and reproduction guide](docs/engineering-guide.md)
