# Reporting security issues

Report checkpoint parsing, origin validation or file access concerns privately to the repository maintainer. Use GitHub private vulnerability reporting when enabled. Include the version, platform, a minimal non-sensitive input and the observed effect. Coordinate disclosure before posting details publicly.

Studio is a single-user loopback service. Local processes may access its shared session. Load checkpoints from trusted sources and verify independent digests. Format validation, bounded archive sizes and disabled pickle reduce exposure while retaining dependency on the Python and NumPy parsers. [Checkpoint security boundaries](docs/architecture.md#phase-6-file-and-rendering-contracts)
