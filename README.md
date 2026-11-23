# Fail-Safe Medical Image Triage

Experimental benchmark for safety-critical diagnostic AI: post-hoc temperature scaling, selective abstention (single-seed vs. 3-seed deep ensemble), split & Mondrian conformal prediction, and GPU-accelerated acquisition-hazard stress-testing on [MedMNIST+](https://medmnist.com/) (224×224).

## Directory Structure

- `config.yaml`: Locked hyperparameters, dataset splits, anatomical flip policy, and `results/` paths.
- `config.smoke.yaml`: Full 6-script end-to-end smoke-test configuration outputting to `results/smoke_e2e/`.
- `src/`: Modular training, safety evaluation, stress-testing, plotting, handoff export, and plumbing verification scripts.
- `tests/`: Offline unit tests validating mathematical identities, tie-invariance, schema checks, and edge cases.
- `results/`: All generated outputs organized into `checkpoints/`, `logits/`, `tables/`, `artifacts/`, `figures/`, `handoff/`, and `smoke_e2e/`.

## Quick Start

See [ANTIGRAVITY_RUNBOOK.md](ANTIGRAVITY_RUNBOOK.md) for step-by-step setup (`uv venv --python 3.12 --seed` + PyTorch `cu128`/`cu130` for RTX 5060 `sm_120`), end-to-end smoke testing, and resumable execution instructions.
