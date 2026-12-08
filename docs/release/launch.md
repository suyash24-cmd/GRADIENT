# Release candidate handoff

**Release description.** GRADIENT 0.1.0rc2 packages a CPU-first tensor engine, eager reverse-mode differentiation, transactional optimizers and exact-resume checkpoints. The full-source archive also includes Studio, an offline browser laboratory powered by the same runtime. Use the wheel for the Python API and the complete source for Studio. Independent RC2 review precedes a stable tag.

**Repository description.** A NumPy-based deep learning framework with inspectable autodiff, reproducible CPU experiments and an interactive local ML studio.

**Suggested topics.** `autograd`, `numpy`, `deep-learning`, `automatic-differentiation`, `machine-learning-systems`, `reproducibility`.

## Private push, after owner approval

The local checkout has no remote. The canonical destination is suyash24-cmd/GRADIENT. The commit includes author metadata from the existing history. Review the historical Git email before making the repository public. Use the creation command only for a new private destination.

```sh
repo=suyash24-cmd/GRADIENT
git status --short
git add -- .
git diff --cached --stat
git diff --cached --check
git diff --cached --name-status
git commit -m "Prepare GRADIENT 0.1.0rc2 and Studio for independent review"
gh repo create "$repo" --private --source=. --remote=origin
git push --set-upstream origin main
```

Before public release, complete the historical email privacy decision, review hosted CI and obtain separate authorization for public visibility.

## Public prerelease, only after separate approval

```sh
repo="$(gh repo view --json nameWithOwner --jq .nameWithOwner)"
gh run list --repo "$repo" --commit "$(git rev-parse HEAD)"
git tag -a v0.1.0rc2 -m "GRADIENT 0.1.0rc2"
git push origin v0.1.0rc2
gh repo edit "$repo" --visibility public --accept-visibility-change-consequences
gh release create v0.1.0rc2 --repo "$repo" --verify-tag --prerelease \
  --title 'GRADIENT 0.1.0rc2' --notes-file docs/release/rc2.md dist/gradient-0.1.0rc2*
```

The PyPI project named `gradient` is an archived DigitalOcean SDK. Capitalization does not allocate a separate distribution name. Wheel installation by file works in a dedicated venv. Any index release requires an owner-approved available distribution name or verified ownership, followed by metadata and installation qualification. [Existing PyPI listing](https://pypi.org/project/gradient/)

## Resume bullets

- Built a NumPy-backed reverse-mode autodiff engine with iterative graph traversal, broadcast-aware VJPs and transactional leaf-gradient updates; verified behavior against 217 CPU PyTorch comparisons.
- Reduced peak traced allocation by 61.05% on a large float32 asymmetric matmul backward workload by contracting disjoint broadcast axes with two wide matrix products.
- Built an offline training laboratory and exact-resume checkpoint system; reproduced all 162 minibatch losses across interrupted and uninterrupted digits training.

## LinkedIn draft for the approved launch

I built GRADIENT to understand what happens between a neural network's forward pass and its next parameter update. A repeated operand like `x*x` has one identity but two derivative contributions. A missing gradient and a zero gradient lead to different optimizer behavior. Both details have executable tests.

The project includes a browser lab where you can train a classifier, inspect its computation graph and draw an 8×8 digit. The 64→64→10 model achieved 95.27% on the official writer-separated UCI digits test. The repository includes the experimental protocol and its limits.

I directed the requirements and review and used AI coding-agent assistance during development. The release includes independent acceptance results alongside the project-owned tests.

## Historical identity protection

All seven reachable commits contain a historical non-noreply identity. A private push discloses it to repository collaborators. A subsequent visibility change exposes it in the raw commits. A mailmap changes rendered attribution only.

Keep the milestone graph private by default. For a public snapshot with pristine milestones retained privately, obtain separate approval to create a fresh public history from the reviewed source. If the owner requires those milestones in public history, first back up all refs in an offline Git bundle, verify the bundle, then work in a disposable mirror. Apply an owner-reviewed mailmap using git-filter-repo to author, committer and tagger identities. Compare every corresponding tree, inspect all refs, recreate affected signed tags, and rerun the email and secret audits before any push. Rewriting changes commit and tag IDs. Keep the private original and ID mapping.
