# GRADIENT 0.1.0rc2 verification

Local packaging qualification uses Python 3.14.10, NumPy 2.5.5, pytest 9.2.0 and CPU torch 2.15.0+cpu. RC1 previously passed independent acceptance with 836 checks. The RC2 reviewer submission includes the same fourteen runtime modules, byte-compared across workspace, RC1 wheel, RC2 wheel and sdist.

| RC2 check | Observed result |
|---|---|
| Core, Studio and architecture | 380 core tests, 52 Studio integration tests and 16 doctests passed |
| Project-owned PyTorch differential suite | 217 comparisons passed |
| Available independently owned tests | Phase 1 and 2 files passed all 62 checks. The other 109 reviewer-owned checks require the independent environment. |
| Packaging | Clean wheel and sdist installs outside checkout, pip dependency checks, five standalone examples in each installation, both README examples against installed wheel |
| Metadata | MIT SPDX expression, canonical GitHub URLs and both LICENSE and NOTICE.md. License and notice bytes agree across distributions and workspace. Only NumPy is a runtime dependency. |
| Studio browser | Reused the Chrome 157 RC1 qualification, including desktop, mobile emulation, all five labs and real training controls. All Studio source and asset files match the previously tested source archive. |

The 665 project-owned checks and 62 locally available independent checks total 727. Hosted CI execution and independent RC2 acceptance remain pending. The build scripts and CI select RC2 distribution files explicitly. Original benchmarks, reviewer evidence and RC1 artifacts remain preserved.

## Audit and privacy

The release audit scans reachable Git blobs and the proposed source list for known credential patterns, private-key headers and personal home paths. The scan found no matches. It excludes local environments, caches, private configuration and raw private records from the source bundle. This check has finite pattern coverage. README file links were checked locally.

Inspection of all reachable author and committer records found one distinct non-noreply address across seven commits. The private identity is omitted here. An authenticated GitHub settings lookup lacked the email-reading scope. Account-linked public commits did not establish a noreply address. The repository Git identity was left untouched. Confirm the exact GitHub-provided address and repository-local use before configuration. The MIT copyright line uses the canonical owner's public GitHub profile name. [Owner profile](https://github.com/suyash24-cmd) · [Privacy procedure](launch.md#historical-identity-protection)

## Reproduction

Run `bash scripts/build-release.sh` and `bash scripts/check-distributions.sh` with the specified Python. For offline use set PIP_NO_INDEX=1 and PIP_FIND_LINKS to the dependency wheelhouse. The differential gate installed the RC2 wheel in a fresh temporary venv with access to pinned external CPU oracle dependencies and checked the import origin before running pytest in isolated mode. The reviewer files ran unchanged. Use the separate evidence archive for historical measurement inputs and the full source archive for Studio. Verify the downloads with `sha256sum -c gradient-0.1.0rc2-SHA256SUMS`. [Release notes](rc2.md) · [Attribution](../../NOTICE.md)
