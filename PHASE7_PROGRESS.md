# Phase 7 progress
Baseline frozen before workspace edits. Commit 64aa23525783e1fbe0e4a827e538a9de54c1ff8b, clean checkout. Accepted wheel and digest under artifacts/phase7/frozen and artifacts/phase7/results. Logical CPU 2 selected, AC offline at inspection. Pending: timing/memory/profile workers, baseline execution, gated optimization, final qualification and review archives.

Timing harness and independent workers are in benchmarks/phase7/. All 15 baseline timing processes completed, covering 22 case/dtype configurations. Cross-backend forward and gradient checks ran outside timing, including post-training state comparisons. Memory groups and baseline profiling are running. Raw worker files and execution-order.jsonl are in artifacts/phase7/results/. Resume only missing workers:
```sh
.venv/bin/python benchmarks/phase7/run.py baseline --a7 artifacts/phase6/env/bin/python --torch artifacts/phase1/torch-cpu/bin/python --output artifacts/phase7/results
```

Baseline complete: 15 timing, 50 separate MLP-memory, five matmul-allocation and one profiler process. The large asymmetric raw right adjoint is 16 MiB, the measured backward traced peak 23.7518 MiB, absolute peak RSS 70.96 MiB. Eight profiled iterations spent 0.291 s of 0.347 s in matmul VJP. Five supplemental diagnostics isolate ownership, wide/native contractions and optimizer allocations.

Candidate gate predeclared before implementation: test one change only, blocking a large broadcasted raw adjoint along a batch dimension that survives in the target. Seek ≥20% lower traced peak and a lower absolute RSS on the measured limiting shape; reject for a repeatable >10% latency regression on the targeted backward or a material regression in the unaffected MLP steps. Existing parity and stability tests plus blocked-path-specific regressions are mandatory.

Trial 1 rejected. Eight installed-wheel regression cases passed. 2 MiB blocking cut peak traced allocation from 23.7518 to 9.38 MiB and process RSS from 70.96 to ~59.1 MiB. Paired median backward regressed 34.857 → 42.425 ms (+21.7%), combined 40.732 → 49.250 ms. Raw paired trials, memory workers, test, kernel patch and the original process order are under results/rejected-blocks/. Trial 2 will replace blocks with two packed wide GEMMs only where left and right operands broadcast over disjoint batch axes and a full raw float32-input adjoint would exceed the threshold. Same acceptance gate. No dense MLP arithmetic change.

Trial 2's runtime is in gradient/_ops.py. It packs the seed by left/right batch coordinates and uses two float64 GEMMs in the large disjoint-batch float32 case. Nine new installed-wheel tests pass (packed strided inputs, asymmetric/interleaved axes, overflow cancellation, subnormal preservation, supported tracked slots and fallback). Fresh a7/a8 pairs and independent a8 memory workers are being recorded. Trial 2 results are at the results root; rejected trial 1 is archived separately.

Packed candidate accepted locally for final qualification. Target backward a7 34.317 ms → a8 30.207 ms; traced peak 23.752 → 9.252 MiB, RSS 70.965 → 57.633 MiB. Combined 40.745 → 38.932 ms. MLP batch 1/32/128 paired step medians 1071/1213/1496 µs → 1092/1181/1467 µs. Nine targeted tests passed. Numerical reduction order can change on the newly packed path. Updated README and architecture. Remaining: qualify final wheel, finish audit/report/plots and archive/deliver; no timing reruns needed if packaged runtime bytes match.

Final wheel built and qualified: 380 core; 216 existing reference tests plus one new native torch packed-path case; all 16 doctests and five examples. Phase 6 three-epoch digits replay on final wheel matched accepted a7 epoch losses/orders/logits/weights. Primary sweep flagged additional small asym tracked-forward, dense-256 and reduction latency differences. Run a separate five-pair focus confirmation with identical clocks/loops and fresh processes to distinguish recurring dispatch costs from suite/order noise; keep original rows.

## Recovery and evidence audit

Focused five-pair measurements are complete. Small asymmetric tracked forward retained a 3.10 µs overhead. The flagged dense-256 backward and broadcast-reduction inference regressions did not recur at their original magnitude. All 156 worker outputs and exit codes were recovered, including 35 rejected-trial workers. The four tables and five SVGs were regenerated in a temporary directory and matched the recorded evidence. The 162-loss digits replay matched the entire a7 reference record.

The final wheel is the same SHA-256 tested in the clean external installation. All 14 runtime modules match the workspace, packed trial wheel, measured environment fingerprint and isolated a8 import. Reused 380 core, 217 distinct PyTorch comparisons, 16 doctests and five examples. Newly ran the available unmodified Phase 1 and 2 reviewer files outside the checkout, with 38 and 24 passes. Later private suites were unavailable. See artifacts/phase7/results/{core,reference,reference-packed,doctest,reviewer}.log and {runtime,evidence}-audit.json. Pending at this milestone: finish docs/phase7-performance.md, seal archives, check Downloads.

## Final disposition

**0.1.0a8 passed local Phase 7 acceptance.** The performance report is docs/phase7-performance.md. The kernel, tests, tolerances and benchmark samples were unchanged during final delivery. The wheel SHA-256 is `e9654d6e48b8984c36509526d6509766c94e1496fb8657ecdd7a5291051280e8`. The source archive, results archive, wheel and SHA256SUMS use the gradient-0.1.0a8 prefix under dist/ and ~/Downloads/. All source and results members are checked against the workspace, including the 14 runtime modules in the final wheel and source archive.

Final evidence covers 380 core tests, 217 CPU PyTorch tests, 16 architecture doctests, 62 local reviewer checks and five examples. Historical private suites from later phases require independent review. All benchmarking and release work is complete. Remaining action is independent acceptance.

```sh
(cd ~/Downloads && sha256sum -c gradient-0.1.0a8-SHA256SUMS)
```
