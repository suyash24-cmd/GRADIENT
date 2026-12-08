# Phase 8 Studio qualification

**Local acceptance passed.** The release adds an isolated Studio application. The submitted a8 wheel SHA-256 is `e9654d6e48b8984c36509526d6509766c94e1496fb8657ecdd7a5291051280e8`. All 14 runtime modules match that wheel byte-for-byte. The existing framework regression and performance suites retain their Phase 7 qualification. No kernel, optimizer or package metadata edits were made.

| Gate | Observed result |
|---|---|
| Studio tests | **52 passed** in 2.53 s on Python 3.14.10 and NumPy 2.5.5 |
| Real training | Four endpoint optimizer trajectories matched a direct GRADIENT loop, including final gradients' effect on weights as observed through full-split metrics and the decision grid. Loss decreased for all four deterministic linear fixtures. |
| Reference trajectory | 50 epochs, 600 real updates. Train loss 0.745147 → 0.018670, validation loss 0.725985 → 0.015166. Final training accuracy 383/384 and validation accuracy 96/96. Active update time 0.906 s on this run. |
| Lifecycle | Pause holds a minibatch boundary. Resume advances the same worker. Stop, reset, competing starts, configuration limits, and shutdown while paused passed. Weak references to tracked Linear outputs expired after cleanup. |
| HTTP and inference | Startup, asset delivery, fixed routes, origin/host checks, request framing and sizes, malformed inputs, and ten digit probability vectors passed. |
| Digit weights | Matching Phase 6 checkpoint continued for 29 epochs. All 29 batch-order hashes matched Phase 5. The final validation metrics matched its recorded values within 2e−6 absolute loss tolerance. Studio validation accuracy 97.9167%, loss 0.07187254. |
| Provenance | 18 Phase 7 records and 12 Phase 5 records verified. Both Studio data projections rebuilt byte-for-byte. All three graph exports match Phase 6 exactly, with 4/6, 7/8 and 13/12 nodes/operand edges. |
| Browser | Chrome 157.0.8103.78, desktop 1440×950 and emulated mobile 390×844. Start, pause, resume, stop, reset, reference loading, boundary expansion, drawing, clearing, digit inference, graph selection and zoom, chart rendering and mobile navigation ran with zero reported console or runtime errors. Six PNGs were captured from the application. |

The first desktop pass prompted a control change. Reset now returns the current configuration to epoch zero, and Load reference explicitly selects the recorded run. Browser and integration qualification were repeated after that change. Local socket binding initially returned `PermissionError: [Errno 1] Operation not permitted` inside the tool sandbox. The successful tests and captures used permission for loopback sockets and a headless browser. Physical mobile devices and other browser engines were outside this verification.

## Commands and evidence

From the repository or extracted source root:

```sh
bash studio/tools/verify.sh
.venv/bin/python -m studio.tools.verify_records
(cd studio/assets && sha256sum -c SHA256SUMS)
```

The first command runs the 52 tests, then uses Chrome’s DevTools pipe against a fresh server. It refreshes screenshots and writes raw results under `artifacts/phase8/`. The byte-level source comparison reads the approved wheel and archived records. For the release bundle, run `sha256sum -c gradient-studio-phase8-SHA256SUMS` beside the archive.

[Integration test log](../artifacts/phase8/tests.log) · [Browser results](../artifacts/phase8/browser.json) · [Provenance audit](../artifacts/phase8/provenance.log) · [Digit and reference build log](../artifacts/phase8/assets.log) · [Screenshots](../studio/screenshots) · [Studio guide](../studio/README.md)
