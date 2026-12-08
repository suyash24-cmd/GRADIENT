# Changelog

## 0.1.0rc2

Applied MIT to original code and documentation, identified the canonical GitHub repository and qualified the release packaging. [Dedicated release notes](docs/release/rc2.md)

## 0.1.0rc1 — local release candidate

The first repository release candidate brings together the independently reviewed a8 tensor engine and the offline Studio. The runtime covers reverse-mode autodiff, dense neural networks, four optimizer configurations, exact training resumption and standalone graph SVGs. Studio adds five laboratories for training, drawing digits, exploring computation graphs and inspecting historical optimizer and CPU measurements.

The RC packages the reviewed Python modules and adds release documentation, browser qualification and installation gates. The supported environment remains CPython 3.14.x and NumPy 2.5.5. RC1 passed independent acceptance with 836 checks. [Qualification report](docs/release/verification.md)
