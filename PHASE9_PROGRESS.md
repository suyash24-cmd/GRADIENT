# Phase 9 release qualification

Independent Phase 8 gate: 836 checks including 171 reviewer-owned. Baseline 053e5f9 (seven commits, seven alpha tags); the accepted Studio files were present as working-tree changes. No Git remote configured at intake. Start from the 14 byte-verified a8 runtime modules. Preserve all original evidence.

In progress: repeat desktop/mobile Chrome qualification and capture a live demo, audit Git history and release inputs, prepare documentation/governance, build and independently test 0.1.0rc1, review the proposed index, seal and copy artifacts. Owner license and repository URL requested. Registry check found an unrelated registered PyPI project named gradient. No publication authorized.

Chrome 157 passed the desktop (1440×950) and mobile emulation (390×844) suite, including live training controls, digit inference, graph selection/zoom and changing benchmark workloads. Six screenshots and 15 real demonstration frames under artifacts/phase9/browser. Fixed the harness's stale startup log race. README, banner, attribution and rc1 build configuration prepared. No historical experiments rerun.

Created engineering/reproduction guidance, contribution and security policies, citation, changelog and third-party notice. License grant and canonical repository URL still await owner approval. Retained candidate name for local files only.

Distribution gates completed outside the checkout: 380 core + 217 CPU reference + 52 Studio + 16 doctests. All five examples passed from both clean wheel and sdist installations. The two available reviewer files passed 62 cases; the other 109 belong to independent review. Configured CI to build both packages and run installation gates. Hosted CI pending. Drafted release notes, governance and owner-only publication commands.

Audit inspected all 104 historic blobs plus proposed public sources. No matching token/private path findings. One non-noreply address in existing Git history needs owner review. Verified UCI CC BY 4.0 conditions, third-party license scope, byte equality of all 14 modules in both RC distributions and a8. The public evidence copy redacts host home prefixes; original archives remain intact.

Final technical status: candidate ready for independent review. Current evidence: 665 project-owned checks and 62 local reviewer checks passed. Full release report: docs/release/verification.md. Actual GIF: docs/release/studio-demo.gif. Final archive and integrity commands:
```sh
python3 scripts/audit-release.py
python3 scripts/bundle-release.py
(cd dist && sha256sum -c gradient-0.1.0rc1-SHA256SUMS)
(cd ~/Downloads && sha256sum -c gradient-0.1.0rc1-SHA256SUMS)
```
Pending owner decisions: license, canonical GitHub destination, disclosure of historical Git email and authorization to publish. Hosted CI and final independent review are outstanding.

RC2: Owner approved MIT and the canonical private repository. RC1 passed independent acceptance with 836 checks. RC1 artifacts retained. Updated packaging, CI and release-specific notes. One unique historical non-noreply address found in author/committer metadata. Awaiting exact copyright holder confirmation and account-verified noreply identity.

RC2 qualification: 665 project-owned checks and 62 local independent checks. Confirmed byte identity of RC1/RC2 runtime, Studio archive content, package MIT metadata and license files; reused accepted Chrome evidence. Owner profile provided the name used on the MIT line. Account email endpoint lacked scope; public commit lookup returned no confirmed noreply. Git identity/history untouched. Release-specific notes included in manifest.
